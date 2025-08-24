import json
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import pandas as pd
from scipy import stats
import argparse

# Set style for visually appealing plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2

class ModelComparisonAnalyzer:
    def __init__(self, results_dir='.'):
        """
        Initialize analyzer to compare multiple model results against true distributions
        
        Args:
            results_dir (str): Directory containing JSON result files from different models
        """
        self.results_dir = results_dir
        self.model_results = {}
        self.load_all_model_results()
    
    def load_all_model_results(self):
        """Load all JSON result files from different models"""
        json_files = glob.glob(os.path.join(self.results_dir, '*.json'))
        
        for file_path in json_files:
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    
                    # Check if this file has the required structure
                    if not self.validate_json_structure(data):
                        print(f"⚠️ Skipping {file_path}: Invalid structure")
                        continue
                    
                    # Extract model name from filename (remove .json and common suffixes)
                    model_name = os.path.basename(file_path).replace('.json', '')
                    model_name = model_name.replace('_results', '').replace('results_', '')
                    
                    # Get dataset name from JSON if available
                    dataset_name = data.get('dataset', 'unknown')
                    
                    self.model_results[model_name] = data
                    self.model_results[model_name]['dataset'] = dataset_name
                    print(f"✓ Loaded model: {model_name} (dataset: {dataset_name})")
                    
            except Exception as e:
                print(f"❌ Error loading {file_path}: {e}")
        
        if not self.model_results:
            print(f"❌ No JSON files found in {self.results_dir}")
        else:
            print(f"📊 Total models loaded: {len(self.model_results)}")
    
    def validate_json_structure(self, data):
        """Validate that JSON has required structure"""
        required_keys = ['test_metrics']
        required_test_metrics = ['true_times', 'pred_times', 'true_types', 'pred_types']
        
        # Check main structure
        if not isinstance(data, dict):
            return False
            
        # Check for test_metrics
        if 'test_metrics' not in data:
            return False
            
        test_metrics = data['test_metrics']
        if not isinstance(test_metrics, dict):
            return False
            
        # Check for required arrays in test_metrics
        for key in required_test_metrics:
            if key not in test_metrics:
                return False
            if not isinstance(test_metrics[key], list):
                return False
                
        return True
    
    def calculate_inter_arrival_times(self, times):
        """Calculate inter-arrival times from event times"""
        if len(times) < 2:
            return []
        times_sorted = sorted(times)
        return [times_sorted[i+1] - times_sorted[i] for i in range(len(times_sorted)-1)]
    
    def plot_inter_time_comparison(self, save_path=None):
        """Compare inter-arrival times: True vs All Model Predictions"""
        if not self.model_results:
            print("❌ No data available for inter-time comparison")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        model_names = list(self.model_results.keys())
        datasets = list(set([data.get('dataset', 'unknown') for data in self.model_results.values()]))
        
        
        
    def safe_get_metric(self, data, metric_path, default=0):
        """Safely get nested metric from data with default fallback"""
        try:
            if metric_path == 'test_metrics.time_rmse':
                return data.get('test_metrics', {}).get('time_rmse', default)
            elif metric_path == 'test_metrics.type_accuracy':
                return data.get('test_metrics', {}).get('type_accuracy', default)
            elif metric_path == 'test_metrics.type_error_rate':
                return data.get('test_metrics', {}).get('type_error_rate', default)
            elif metric_path == 'test_metrics.log_likelihood':
                return data.get('test_metrics', {}).get('log_likelihood', default)
            elif metric_path == 'test_metrics.loss':
                return data.get('test_metrics', {}).get('loss', default)
            elif metric_path == 'otd':
                return data.get('otd', default)
            else:
                return default
        except:
            return default
        
        # Collect data from all models
        true_inter_times = {}
        pred_inter_times = {}
        
        for model_name, data in self.model_results.items():
            try:
                true_times = data.get('test_metrics', {}).get('true_times', [])
                pred_times = data.get('test_metrics', {}).get('pred_times', [])
                
                true_inter_times[model_name] = self.calculate_inter_arrival_times(true_times)
                pred_inter_times[model_name] = self.calculate_inter_arrival_times(pred_times)
            except Exception as e:
                print(f"⚠️ Error processing {model_name}: {e}")
                true_inter_times[model_name] = []
                pred_inter_times[model_name] = []
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(self.model_results)))
        
        # 1. True vs Predicted Histograms (Overlaid)
        ax1 = axes[0, 0]
        
        # Plot TRUE distribution (same across all models, so use first one)
        first_model = list(true_inter_times.keys())[0]
        true_times = true_inter_times[first_model]
        if true_times:
            ax1.hist(true_times, bins=25, alpha=0.8, label=f'TRUE (n={len(true_times)})', 
                    color='black', density=True, histtype='step', linewidth=3)
        
        # Plot each model's predictions
        for i, (model, times) in enumerate(pred_inter_times.items()):
            if times:
                ax1.hist(times, bins=25, alpha=0.6, label=f'{model} (n={len(times)})', 
                        color=colors[i], density=True)
        
        ax1.set_title('Inter-arrival Time Distributions: True vs Models', fontweight='bold', fontsize=14)
        ax1.set_xlabel('Inter-arrival Time', fontsize=12)
        ax1.set_ylabel('Density (log scale)', fontsize=12)
        ax1.set_yscale('log')
        ax1.legend(fontsize=10, loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # 2. Violin Plot Comparison
        ax2 = axes[0, 1]
        all_data = []
        all_labels = []
        
        # Add true data first
        if true_times:
            all_data.append(true_times)
            all_labels.append(f'TRUE\n(μ={np.mean(true_times):.3f})')
        
        # Add model predictions
        for model, times in pred_inter_times.items():
            if times:
                all_data.append(times)
                all_labels.append(f'{model}\n(μ={np.mean(times):.3f})')
        
        if all_data:
            # Create violin plot
            parts = ax2.violinplot(all_data, positions=range(1, len(all_data) + 1), 
                                  showmeans=True, showmedians=True)
            
            # Color the violins
            for i, pc in enumerate(parts['bodies']):
                if i == 0:  # TRUE distribution
                    pc.set_facecolor('black')
                    pc.set_alpha(0.7)
                else:
                    pc.set_facecolor(colors[i-1])
                    pc.set_alpha(0.7)
            
            ax2.set_xticks(range(1, len(all_labels) + 1))
            ax2.set_xticklabels(all_labels, fontsize=10)
        
        ax2.set_title('Inter-arrival Time Distributions Comparison', fontweight='bold', fontsize=14)
        ax2.set_ylabel('Inter-arrival Time (log scale)', fontsize=12)
        ax2.set_yscale('log')
        ax2.tick_params(axis='x', rotation=45, labelsize=10)
        ax2.grid(True, alpha=0.3)
        
        # 3. Statistical Comparison Table
        ax3 = axes[1, 0]
        ax3.axis('off')
        
        # Calculate statistics for each distribution
        stats_data = []
        
        # True statistics
        if true_times:
            stats_data.append(['TRUE', len(true_times), f'{np.mean(true_times):.4f}', 
                             f'{np.std(true_times):.4f}', f'{np.median(true_times):.4f}'])
        
        # Model statistics
        for model, times in pred_inter_times.items():
            if times:
                stats_data.append([model, len(times), f'{np.mean(times):.4f}', 
                                 f'{np.std(times):.4f}', f'{np.median(times):.4f}'])
        
        if stats_data:
            table = ax3.table(cellText=stats_data,
                            colLabels=['Distribution', 'Count', 'Mean', 'Std', 'Median'],
                            cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(11)
            table.scale(1, 2)
            
            # Style the table
            for i in range(len(stats_data[0])):
                table[(0, i)].set_facecolor('darkblue')
                table[(0, i)].set_text_props(weight='bold', color='white')
            
            # Highlight TRUE row
            for i in range(len(stats_data[0])):
                table[(1, i)].set_facecolor('lightgray')
                table[(1, i)].set_text_props(weight='bold')
        
        ax3.set_title('Statistical Summary: Inter-arrival Times', fontweight='bold', fontsize=14, pad=20)
        
        # 4. KS Test Results (Model vs True)
        ax4 = axes[1, 1]
        
        if true_times and len(pred_inter_times) > 0:
            ks_results = []
            model_names_ks = []
            
            for model, times in pred_inter_times.items():
                if times and len(times) > 1:
                    ks_stat, p_value = stats.ks_2samp(true_times, times)
                    ks_results.append(ks_stat)
                    model_names_ks.append(f'{model}\n(p={p_value:.4f})')
            
            if ks_results:
                bars = ax4.bar(range(len(ks_results)), ks_results, 
                              color=colors[:len(ks_results)], alpha=0.8, edgecolor='black')
                ax4.set_xticks(range(len(ks_results)))
                ax4.set_xticklabels(model_names_ks, fontsize=10)
                ax4.set_title('KS Test: Model vs True Distribution\n(Lower = More Similar)', 
                             fontweight='bold', fontsize=14)
                ax4.set_ylabel('KS Statistic', fontsize=12)
                ax4.grid(True, alpha=0.3)
                
                # Add value labels on bars
                for bar, value in zip(bars, ks_results):
                    height = bar.get_height()
                    ax4.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                            f'{value:.4f}', ha='center', va='bottom', fontweight='bold')
        
    def save_plot_dual_format(self, fig, base_path):
        """Save plot in both PNG and SVG formats"""
        png_path = base_path.replace('.png', '.png')
        svg_path = base_path.replace('.png', '.svg')
        
        # Save PNG
        fig.savefig(png_path, dpi=300, bbox_inches='tight', format='png')
        print(f"💾 Saved PNG: {png_path}")
        
        # Save SVG
        fig.savefig(svg_path, bbox_inches='tight', format='svg')
        print(f"💾 Saved SVG: {svg_path}")
        
        return png_path, svg_path
    
    def plot_time_predictions_comparison(self, save_path=None):
        """Compare predicted event times vs true event times in histogram format"""
        if not self.model_results:
            print("❌ No data available for time predictions comparison")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        model_names = list(self.model_results.keys())
        datasets = list(set([data.get('dataset', 'unknown') for data in self.model_results.values()]))
        
      
        
        # Collect time data from all models
        true_times_data = {}
        pred_times_data = {}
        
        for model_name, data in self.model_results.items():
            try:
                true_times = data.get('test_metrics', {}).get('true_times', [])
                pred_times = data.get('test_metrics', {}).get('pred_times', [])
                
                true_times_data[model_name] = true_times
                pred_times_data[model_name] = pred_times
            except Exception as e:
                print(f"⚠️ Error processing {model_name}: {e}")
                true_times_data[model_name] = []
                pred_times_data[model_name] = []
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(self.model_results)))
        
        # 1. Overlaid Histograms: True vs All Predictions
        ax1 = axes[0, 0]
        
        # Plot TRUE distribution (same across all models, so use first one)
        first_model = list(true_times_data.keys())[0]
        true_times = true_times_data[first_model]
        if true_times:
            ax1.hist(true_times, bins=30, alpha=0.8, label=f'TRUE (n={len(true_times)})', 
                    color='black', density=True, histtype='step', linewidth=3)
        
        # Plot each model's predictions
        for i, (model, times) in enumerate(pred_times_data.items()):
            if times:
                # Ensure same length for fair comparison
                min_len = min(len(true_times), len(times)) if true_times else len(times)
                times_subset = times[:min_len] if times else []
                ax1.hist(times_subset, bins=30, alpha=0.6, label=f'{model} (n={len(times_subset)})', 
                        color=colors[i], density=True)
        
        ax1.set_title('Event Time Distributions: True vs Model Predictions', fontweight='bold', fontsize=14)
        ax1.set_xlabel('Event Time', fontsize=12)
        ax1.set_ylabel('Density (log scale)', fontsize=12)
        ax1.set_yscale('log')
        ax1.legend(fontsize=10, loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # 2. Violin Plot Comparison
        ax2 = axes[0, 1]
        all_data = []
        all_labels = []
        
        # Add true data first
        if true_times:
            all_data.append(true_times)
            all_labels.append(f'TRUE\n(μ={np.mean(true_times):.3f})')
        
        # Add model predictions
        for model, times in pred_times_data.items():
            if times:
                # Use same length as true times for fair comparison
                min_len = min(len(true_times), len(times)) if true_times else len(times)
                times_subset = times[:min_len]
                all_data.append(times_subset)
                all_labels.append(f'{model}\n(μ={np.mean(times_subset):.3f})')
        
        if all_data:
            # Create violin plot
            parts = ax2.violinplot(all_data, positions=range(1, len(all_data) + 1), 
                                  showmeans=True, showmedians=True)
            
            # Color the violins
            for i, pc in enumerate(parts['bodies']):
                if i == 0:  # TRUE distribution
                    pc.set_facecolor('black')
                    pc.set_alpha(0.7)
                else:
                    pc.set_facecolor(colors[i-1])
                    pc.set_alpha(0.7)
            
            ax2.set_xticks(range(1, len(all_labels) + 1))
            ax2.set_xticklabels(all_labels, fontsize=10)
        
        ax2.set_title('Event Time Distributions Comparison', fontweight='bold', fontsize=14)
        ax2.set_ylabel('Event Time (log scale)', fontsize=12)
        ax2.set_yscale('log')
        ax2.tick_params(axis='x', rotation=45, labelsize=10)
        ax2.grid(True, alpha=0.3)
        
        # 3. Scatter Plot: True vs Predicted (for each model)
        ax3 = axes[1, 0]
        
        for i, (model, pred_times) in enumerate(pred_times_data.items()):
            if pred_times and true_times:
                min_len = min(len(true_times), len(pred_times))
                true_subset = true_times[:min_len]
                pred_subset = pred_times[:min_len]
                
                ax3.scatter(true_subset, pred_subset, alpha=0.6, label=f'{model}', 
                           color=colors[i], s=20)
        
        if true_times:
            # Add perfect prediction line
            min_time = min(min(true_times), min([min(times) for times in pred_times_data.values() if times]))
            max_time = max(max(true_times), max([max(times) for times in pred_times_data.values() if times]))
            ax3.plot([min_time, max_time], [min_time, max_time], 'r--', alpha=0.8, linewidth=2, label='Perfect Prediction')
        
        ax3.set_title('True vs Predicted Event Times', fontweight='bold', fontsize=14)
        ax3.set_xlabel('True Event Time', fontsize=12)
        ax3.set_ylabel('Predicted Event Time', fontsize=12)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # 4. Statistical Summary Table
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        # Calculate statistics and prediction errors
        stats_data = []
        
        # True statistics
        if true_times:
            stats_data.append(['TRUE', len(true_times), f'{np.mean(true_times):.4f}', 
                             f'{np.std(true_times):.4f}', 'N/A', 'N/A'])
        
        # Model statistics with RMSE
        for model, pred_times in pred_times_data.items():
            if pred_times and true_times:
                min_len = min(len(true_times), len(pred_times))
                true_subset = np.array(true_times[:min_len])
                pred_subset = np.array(pred_times[:min_len])
                
                rmse = np.sqrt(np.mean((pred_subset - true_subset)**2))
                mae = np.mean(np.abs(pred_subset - true_subset))
                
                stats_data.append([model, len(pred_subset), f'{np.mean(pred_subset):.4f}', 
                                 f'{np.std(pred_subset):.4f}', f'{rmse:.4f}', f'{mae:.4f}'])
        
        if stats_data:
            table = ax4.table(cellText=stats_data,
                            colLabels=['Model', 'Count', 'Mean', 'Std', 'RMSE', 'MAE'],
                            cellLoc='center', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 2.5)
            
            # Style the table
            for i in range(len(stats_data[0])):
                table[(0, i)].set_facecolor('darkblue')
                table[(0, i)].set_text_props(weight='bold', color='white')
            
            # Highlight TRUE row
            for i in range(len(stats_data[0])):
                table[(1, i)].set_facecolor('lightgray')
                table[(1, i)].set_text_props(weight='bold')
        
        ax4.set_title('Statistical Summary: Event Times\n(RMSE & MAE vs True)', fontweight='bold', fontsize=14, pad=20)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            self.save_plot_dual_format(plt.gcf(), save_path)
        plt.show()
    
    def plot_event_type_comparison(self, save_path=None):
        """Compare event type distributions: True vs All Model Predictions"""
        if not self.model_results:
            print("❌ No data available for event type comparison")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        model_names = list(self.model_results.keys())
        datasets = list(set([data.get('dataset', 'unknown') for data in self.model_results.values()]))
        
     
        
        # Collect event type data
        true_type_counts = {}
        pred_type_counts = {}
        
        for model_name, data in self.model_results.items():
            try:
                true_types = data.get('test_metrics', {}).get('true_types', [])
                pred_types = data.get('test_metrics', {}).get('pred_types', [])
                
                true_type_counts[model_name] = Counter(true_types)
                pred_type_counts[model_name] = Counter(pred_types)
            except Exception as e:
                print(f"⚠️ Error processing {model_name}: {e}")
                true_type_counts[model_name] = Counter()
                pred_type_counts[model_name] = Counter()
        
        # Get all unique types across all models
        all_types = set()
        for counter in list(true_type_counts.values()) + list(pred_type_counts.values()):
            all_types.update(counter.keys())
        all_types = sorted(list(all_types))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(self.model_results)))
        
        # 1. True vs Predicted Bar Plot
        ax1 = axes[0, 0]
        x = np.arange(len(all_types))
        width = 0.8 / (len(self.model_results) + 1)  # +1 for true distribution
        
        # Plot TRUE distribution (use first model's true types as they should be the same)
        first_model = list(true_type_counts.keys())[0]
        true_counts = [true_type_counts[first_model].get(event_type, 0) for event_type in all_types]
        ax1.bar(x - width * len(self.model_results) / 2, true_counts, width, 
               label=f'TRUE (n={sum(true_counts)})', color='black', alpha=0.8, edgecolor='black')
        
        # Plot each model's predictions
        for i, (model, counter) in enumerate(pred_type_counts.items()):
            counts = [counter.get(event_type, 0) for event_type in all_types]
            offset = width * (i - (len(self.model_results) - 1) / 2)
            ax1.bar(x + offset, counts, width, label=f'{model} (n={sum(counts)})', 
                   color=colors[i], alpha=0.7, edgecolor='black')
        
        ax1.set_title('Event Type Counts: True vs Models', fontweight='bold', fontsize=14)
        ax1.set_xlabel('Event Type', fontsize=12)
        ax1.set_ylabel('Count (log scale)', fontsize=12)
        ax1.set_yscale('log')
        ax1.set_xticks(x)
        ax1.set_xticklabels([f'Type {t}' for t in all_types])
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # 2. Proportion Comparison (Normalized)
        ax2 = axes[0, 1]
        
        # Calculate proportions
        true_props = np.array(true_counts) / (sum(true_counts) + 1e-8)
        ax2.bar(x - width/2, true_props, width, label='TRUE', color='black', alpha=0.8)
        
        for i, (model, counter) in enumerate(pred_type_counts.items()):
            counts = [counter.get(event_type, 0) for event_type in all_types]
            props = np.array(counts) / (sum(counts) + 1e-8)
            ax2.bar(x + width/2 + i*width*0.8, props, width*0.8, 
                   label=model, color=colors[i], alpha=0.7)
        
        ax2.set_title('Event Type Proportions: True vs Models', fontweight='bold', fontsize=14)
        ax2.set_xlabel('Event Type', fontsize=12)
        ax2.set_ylabel('Proportion', fontsize=12)
        ax2.set_xticks(x)
        ax2.set_xticklabels([f'Type {t}' for t in all_types])
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # 3. Chi-square Test Results
        ax3 = axes[1, 0]
        
        chi2_results = []
        model_names_chi2 = []
        
        for model, counter in pred_type_counts.items():
            pred_counts = [counter.get(event_type, 0) for event_type in all_types]
            
            # Only perform chi-square if both have positive counts
            if sum(true_counts) > 0 and sum(pred_counts) > 0:
                # Add small constant to avoid zero expected frequencies
                true_counts_adj = np.array(true_counts) + 1e-8
                pred_counts_adj = np.array(pred_counts) + 1e-8
                
                try:
                    chi2_stat, p_value = stats.chisquare(pred_counts_adj, true_counts_adj)
                    chi2_results.append(chi2_stat)
                    model_names_chi2.append(f'{model}\n(p={p_value:.4f})')
                except:
                    chi2_results.append(0)
                    model_names_chi2.append(f'{model}\n(p=N/A)')
        
        if chi2_results:
            bars = ax3.bar(range(len(chi2_results)), chi2_results, 
                          color=colors[:len(chi2_results)], alpha=0.8, edgecolor='black')
            ax3.set_xticks(range(len(chi2_results)))
            ax3.set_xticklabels(model_names_chi2, fontsize=10)
            ax3.set_title('Chi-square Test: Model vs True Distribution\n(Lower = More Similar)', 
                         fontweight='bold', fontsize=14)
            ax3.set_ylabel('Chi-square Statistic', fontsize=12)
            ax3.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, chi2_results):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                        f'{value:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # 4. Summary Statistics Table
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        stats_data = []
        
        # True distribution stats
        total_true = sum(true_counts)
        unique_types_true = len([c for c in true_counts if c > 0])
        most_common_true = all_types[np.argmax(true_counts)] if true_counts else 'N/A'
        stats_data.append(['TRUE', total_true, unique_types_true, f'Type {most_common_true}'])
        
        # Model distribution stats
        for model, counter in pred_type_counts.items():
            counts = [counter.get(event_type, 0) for event_type in all_types]
            total_pred = sum(counts)
            unique_types_pred = len([c for c in counts if c > 0])
            most_common_pred = all_types[np.argmax(counts)] if counts else 'N/A'
            stats_data.append([model, total_pred, unique_types_pred, f'Type {most_common_pred}'])
        
        table = ax4.table(cellText=stats_data,
                        colLabels=['Distribution', 'Total Events', 'Unique Types', 'Most Common'],
                        cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2.5)
        
        # Style the table
        for i in range(len(stats_data[0])):
            table[(0, i)].set_facecolor('darkblue')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Highlight TRUE row
        for i in range(len(stats_data[0])):
            table[(1, i)].set_facecolor('lightgray')
            table[(1, i)].set_text_props(weight='bold')
        
        ax4.set_title('Summary Statistics: Event Types', fontweight='bold', fontsize=14, pad=20)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            self.save_plot_dual_format(plt.gcf(), save_path)
        plt.show()
    
    def plot_performance_summary(self, save_path=None):
        """Plot performance metrics comparison across all models"""
        if not self.model_results:
            print("❌ No data available for performance comparison")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        model_names = list(self.model_results.keys())
        datasets = list(set([data.get('dataset', 'unknown') for data in self.model_results.values()]))
        
        fig.suptitle(f'Model Performance Comparison\n'
                     f'Models: {", ".join(model_names)} | Datasets: {", ".join(datasets)}', 
                     fontsize=16, fontweight='bold', y=0.95)
        
        # Extract metrics safely
        metrics = {
            'Time RMSE': [self.safe_get_metric(data, 'test_metrics.time_rmse', 0) for data in self.model_results.values()],
            'Type Accuracy': [self.safe_get_metric(data, 'test_metrics.type_accuracy', 0) for data in self.model_results.values()],
            'Type Error Rate': [self.safe_get_metric(data, 'test_metrics.type_error_rate', 0) for data in self.model_results.values()],
            'Log Likelihood': [abs(self.safe_get_metric(data, 'test_metrics.log_likelihood', 0)) for data in self.model_results.values()],
            'Loss': [self.safe_get_metric(data, 'test_metrics.loss', 0) for data in self.model_results.values()],
            'OTD': [self.safe_get_metric(data, 'otd', 0) for data in self.model_results.values()]
        }
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
        
        for idx, (metric, values) in enumerate(metrics.items()):
            ax = axes[idx//3, idx%3]
            bars = ax.bar(model_names, values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
            ax.set_title(f'{metric}', fontweight='bold', fontsize=14)
            ax.set_ylabel(metric, fontsize=12)
            
            # Add value labels on bars
            for bar, value, model in zip(bars, values, model_names):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                       f'{value:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)
            
            ax.tick_params(axis='x', rotation=45, labelsize=10)
            ax.grid(True, alpha=0.3)
            
            # Highlight best performing model
            if metric == 'Type Accuracy':
                best_idx = np.argmax(values)
            else:
                best_idx = np.argmin(values)
            bars[best_idx].set_edgecolor('red')
            bars[best_idx].set_linewidth(3)
        
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            self.save_plot_dual_format(plt.gcf(), save_path)
        plt.show()
    
    def debug_json_structure(self):
        """Debug function to print structure of loaded JSON files"""
        print("\n🔍 DEBUG: JSON Structure Analysis")
        print("=" * 50)
    
    def run_comparison_analysis(self, output_dir=None, debug=False):
        """Run complete model comparison analysis"""
        if debug:
            self.debug_json_structure()
        
        if not self.model_results:
            print("❌ No model data loaded for comparison.")
            return
        
        if output_dir is None:
            output_dir = self.results_dir
        
        save_dir = os.path.join(output_dir, "model_comparison_analysis")
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"🚀 Starting model comparison analysis for {len(self.model_results)} models...")
        print(f"📁 Results will be saved to: {save_dir}")
        
        try:
            # Generate comparison plots
            print("📊 Generating performance comparison...")
            self.plot_performance_summary(os.path.join(save_dir, 'model_performance_comparison.png'))
            
            print("⏰ Comparing inter-arrival time distributions...")
            self.plot_inter_time_comparison(os.path.join(save_dir, 'inter_time_vs_true_comparison.png'))
            
            print("🎯 Comparing event type distributions...")
            self.plot_event_type_comparison(os.path.join(save_dir, 'event_type_vs_true_comparison.png'))
            
            print("📈 Comparing predicted vs true event times...")
            self.plot_time_predictions_comparison(os.path.join(save_dir, 'time_predictions_vs_true_comparison.png'))
            
            print(f"✅ Model comparison analysis complete! Results saved to: {save_dir}")
            return save_dir
            
        except Exception as e:
            print(f"❌ Error during analysis: {e}")
            if debug:
                import traceback
                traceback.print_exc()
            return None
        
        json_files = glob.glob(os.path.join(self.results_dir, '*.json'))
        
        for file_path in json_files[:3]:  # Check first 3 files
            print(f"\n📁 File: {os.path.basename(file_path)}")
            try:
                with open(file_path, 'r') as f:
                    data = json.load(f)
                    
                print(f"   Main keys: {list(data.keys())}")
                
                if 'test_metrics' in data:
                    print(f"   test_metrics keys: {list(data['test_metrics'].keys())}")
                    tm = data['test_metrics']
                    for key in ['true_times', 'pred_times', 'true_types', 'pred_types']:
                        if key in tm:
                            print(f"   {key}: {type(tm[key])} with {len(tm[key])} items")
                else:
                    print("   ⚠️ No 'test_metrics' key found")
                    
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        print("=" * 50)
        
        if output_dir is None:
            output_dir = self.results_dir
        
        save_dir = os.path.join(output_dir, "model_comparison_analysis")
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"🚀 Starting model comparison analysis for {len(self.model_results)} models...")
        print(f"📁 Results will be saved to: {save_dir}")
        
        # Generate comparison plots
        print("📊 Generating performance comparison...")
        self.plot_performance_summary(os.path.join(save_dir, 'model_performance_comparison.png'))
        
        print("⏰ Comparing inter-arrival time distributions...")
        self.plot_inter_time_comparison(os.path.join(save_dir, 'inter_time_vs_true_comparison.png'))
        
        print("🎯 Comparing event type distributions...")
        self.plot_event_type_comparison(os.path.join(save_dir, 'event_type_vs_true_comparison.png'))
        
        print(f"✅ Model comparison analysis complete! Results saved to: {save_dir}")
        return save_dir

def main():
    """Main function with command line argument support"""
    parser = argparse.ArgumentParser(description='Compare multiple model results against true distributions')
    parser.add_argument('--results_dir', '-d', default='.', 
                       help='Directory containing JSON result files from different models')
    parser.add_argument('--output_dir', '-o', default=None,
                       help='Output directory for comparison results (default: same as results_dir)')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode to show JSON structure')
    
    args = parser.parse_args()
    
    print(f"🔍 Initializing model comparison analyzer...")
    print(f"   📁 Results directory: {args.results_dir}")
    
    analyzer = ModelComparisonAnalyzer(results_dir=args.results_dir)
    
    if not analyzer.model_results:
        print("❌ No valid model results found.")
        print("💡 Trying debug mode to check file structures...")
        analyzer.debug_json_structure()
        return
    
    # Set output directory
    output_dir = args.output_dir if args.output_dir else args.results_dir
    
    # Run comparison analysis
    analyzer.run_comparison_analysis(output_dir, debug=args.debug)

if __name__ == "__main__":
    # Command line interface
    main()
    
    # Alternative direct usage:
    # analyzer = ModelComparisonAnalyzer(results_dir="./model_results")
    # analyzer.run_comparison_analysis(output_dir="./analysis")