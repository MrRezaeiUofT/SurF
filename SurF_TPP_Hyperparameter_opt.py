"""
SurF Model Hyperparameter Optimization Script

This script performs hyperparameter optimization for the SurF model,
compares it with baseline models, and generates comprehensive analysis plots.
"""

import os
import sys
import json
import time
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.cuda import amp
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple, Any
import itertools
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

# Import all necessary components from the main code
# (In practice, you would import these from separate modules)
# For this script, we'll assume the main code classes are available

# Import the main classes and functions from your provided code
# You would typically do: from main_code import EventSequence, TPPDataLoader, SurFTPPModel, etc.
# Since we can't import directly, I'll include the essential classes here

# Essential imports that need to be available
from sklearn.metrics import classification_report, confusion_matrix
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy import stats
import hashlib
from SurF_TPP_Final import TPPDataLoader,SurFTPPModel, RMTPPModel, NHPModel, UnifiedTrainer
# ==================== HYPERPARAMETER OPTIMIZATION CONFIGURATION ====================

@dataclass
class HyperparamConfig:
    """Configuration for hyperparameter optimization"""
    hidden_dim: int
    num_heads: int
    num_layers: int
    dropout: float
    learning_rate: float
    weight_decay: float
    batch_size: int
    num_epochs: int
    use_cosine_scheduler: bool
    cosine_T_0: int
    
    def to_dict(self):
        return asdict(self)

class HyperparameterOptimizer:
    """
    Hyperparameter optimizer for SurF model with comprehensive evaluation
    """
    
    def __init__(self, 
                 dataset_name: str = 'retweet',
                 data_dir: str = 'data',
                 results_dir: str = None,
                 device: str = None,
                 random_seed: int = 42,
                 max_trials: int = 50,
                 early_stopping_patience: int = 10):
        
        self.dataset_name = dataset_name
        self.data_dir = data_dir
        self.results_dir = results_dir or f'hyperopt_results_{dataset_name}'
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.random_seed = random_seed
        self.max_trials = max_trials
        self.early_stopping_patience = early_stopping_patience
        
        # Create results directory
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Initialize data loader (shared across all trials)
        self.loader = None
        self.baseline_results = {}
        
        # Trial tracking
        self.trial_results = []
        self.best_config = None
        self.best_score = float('inf')
        
        # Set random seeds
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        
        print(f"Hyperparameter Optimizer initialized:")
        print(f"  Dataset: {dataset_name}")
        print(f"  Device: {self.device}")
        print(f"  Max trials: {max_trials}")
        print(f"  Results dir: {self.results_dir}")
    
    def load_data(self):
        """Load dataset once for all trials"""
        print("Loading dataset...")
        self.loader = TPPDataLoader(
            self.data_dir, 
            self.dataset_name, 
            self.device, 
            self.random_seed
        )
        self.loader.load_data()
        print(f"Dataset loaded: {len(self.loader.train_data)} train, "
              f"{len(self.loader.dev_data)} dev, {len(self.loader.test_data)} test sequences")
    
    def define_search_space(self):
        """Define hyperparameter search space"""
        search_space = {
            'hidden_dim': [64, 128, 256],
            'num_heads': [2, 4, 8],
            'num_layers': [1, 2, 3, 4],
            'dropout': [0.05, 0.1, 0.2, 0.3],
            'learning_rate': [5e-4, 1e-3, 2e-3, 5e-3],
            'weight_decay': [1e-5, 1e-4, 1e-3],
            'batch_size': [16, 32, 64],
            'num_epochs': [5, 7, 10],
            'use_cosine_scheduler': [True, False],
            'cosine_T_0': [5, 10, 15]
        }
        return search_space
    
    def sample_configuration(self, search_space: Dict) -> HyperparamConfig:
        """Sample a random configuration from search space"""
        config = {}
        for param, values in search_space.items():
            config[param] = np.random.choice(values)
        
        # Ensure compatibility constraints
        if config['num_heads'] > config['hidden_dim'] // 16:
            config['num_heads'] = max(1, config['hidden_dim'] // 32)
        
        return HyperparamConfig(**config)
    
    def evaluate_configuration(self, config: HyperparamConfig, trial_idx: int) -> Dict:
        """Evaluate a single configuration"""
        print(f"\nTrial {trial_idx + 1}/{self.max_trials}")
        print(f"Configuration: {config.to_dict()}")
        
        trial_start_time = time.time()
        
        try:
            # Create model
            model = SurFTPPModel(
                num_event_types=self.loader.num_event_types,
                hidden_dim=config.hidden_dim,
                num_heads=config.num_heads,
                num_layers=config.num_layers,
                dropout=config.dropout
            )
            
            # Create trainer configuration
            trainer_config = {
                'learning_rate': config.learning_rate,
                'weight_decay': config.weight_decay,
                'use_cosine_scheduler': config.use_cosine_scheduler,
                'cosine_T_0': config.cosine_T_0,
                'cosine_T_mult': 2,
                'use_mixed_precision': True,
                'gradient_accumulation_steps': 1,
                'eval_interval': max(1, config.num_epochs // 10),
                'print_interval': max(1, config.num_epochs // 5),
                'dataset_name': self.dataset_name,
                'results_dir': self.results_dir,
                'dropout': config.dropout
            }
            
            # Train model
            trainer = UnifiedTrainer(model, "SurF", self.device, trainer_config)
            trainer.train(
                loader=self.loader,
                num_epochs=config.num_epochs,
                batch_size=config.batch_size
            )
            
            # Evaluate on validation set
            dev_metrics = trainer.evaluate(self.loader, 'dev', config.batch_size)
            
            # Evaluate on test set (only if dev performance is reasonable)
            test_metrics = None
            if dev_metrics['loss'] < 10.0:  # Reasonable loss threshold
                test_metrics = trainer.evaluate(self.loader, 'test', config.batch_size)
            
            trial_time = time.time() - trial_start_time
            
            # Calculate composite score (lower is better)
            # Combine multiple metrics with weights
            if test_metrics and test_metrics['num_predictions'] > 0:
                composite_score = (
                    dev_metrics['loss'] * 0.4 +
                    dev_metrics['time_rmse'] * 0.3 +
                    dev_metrics['type_error_rate'] * 0.3
                )
                use_test = True
            else:
                composite_score = (
                    dev_metrics['loss'] * 0.5 +
                    dev_metrics['time_rmse'] * 0.25 +
                    dev_metrics['type_error_rate'] * 0.25
                )
                use_test = False
                test_metrics = {'loss': float('inf'), 'time_rmse': float('inf'), 
                               'type_error_rate': 1.0, 'num_predictions': 0}
            
            result = {
                'trial_idx': trial_idx,
                'config': config.to_dict(),
                'dev_metrics': dev_metrics,
                'test_metrics': test_metrics,
                'composite_score': composite_score,
                'training_time': trial_time,
                'model_parameters': sum(p.numel() for p in model.parameters()),
                'converged': use_test,
                'train_history': trainer.train_history[-10:] if trainer.train_history else []  # Last 10 epochs
            }
            
            print(f"  Dev Loss: {dev_metrics['loss']:.4f}")
            print(f"  Dev Time RMSE: {dev_metrics['time_rmse']:.4f}")
            print(f"  Dev Type Error: {dev_metrics['type_error_rate']:.4f}")
            print(f"  Composite Score: {composite_score:.4f}")
            print(f"  Training Time: {trial_time:.2f}s")
            print(f"  Converged: {use_test}")
            
            return result
            
        except Exception as e:
            print(f"  Trial failed with error: {e}")
            import traceback
            traceback.print_exc()
            
            return {
                'trial_idx': trial_idx,
                'config': config.to_dict(),
                'dev_metrics': {'loss': float('inf'), 'time_rmse': float('inf'), 
                               'type_error_rate': 1.0, 'num_predictions': 0},
                'test_metrics': {'loss': float('inf'), 'time_rmse': float('inf'), 
                                'type_error_rate': 1.0, 'num_predictions': 0},
                'composite_score': float('inf'),
                'training_time': 0.0,
                'model_parameters': 0,
                'converged': False,
                'error': str(e),
                'train_history': []
            }
    
    def run_baseline_models(self):
        """Run baseline models for comparison"""
        print("\nRunning baseline models for comparison...")
        
        baseline_config = {
            'hidden_dim': 128,
            'dropout': 0.1,
            'learning_rate': 2e-3,
            'weight_decay': 1e-4,
            'batch_size': 32,
            'num_epochs': 20,
            'use_cosine_scheduler': True,
            'scheduler_step': 8,
            'scheduler_gamma': 0.9,
            'eval_interval': 5,
            'print_interval': 5,
            'dataset_name': self.dataset_name,
            'results_dir': self.results_dir,
            'use_mixed_precision': True,
            'gradient_accumulation_steps': 1
        }
        
        baseline_models = [
            (RMTPPModel, "RMTPP"),
            (NHPModel, "NHP")
        ]
        
        for model_class, model_name in baseline_models:
            try:
                print(f"\nTraining {model_name}...")
                start_time = time.time()
                
                # Create model
                model = model_class(
                    num_event_types=self.loader.num_event_types,
                    hidden_dim=baseline_config['hidden_dim'] * 2,  # Larger for baselines
                    dropout=baseline_config['dropout']
                )
                
                # Train
                trainer = UnifiedTrainer(model, model_name, self.device, baseline_config)
                trainer.train(
                    loader=self.loader,
                    num_epochs=baseline_config['num_epochs'],
                    batch_size=baseline_config['batch_size']
                )
                
                # Evaluate
                test_metrics = trainer.evaluate(self.loader, 'test', baseline_config['batch_size'])
                training_time = time.time() - start_time
                
                self.baseline_results[model_name] = {
                    'test_metrics': test_metrics,
                    'training_time': training_time,
                    'model_parameters': sum(p.numel() for p in model.parameters())
                }
                
                print(f"  {model_name} completed in {training_time:.2f}s")
                print(f"    Test Loss: {test_metrics['loss']:.4f}")
                print(f"    Test Time RMSE: {test_metrics['time_rmse']:.4f}")
                print(f"    Test Type Error: {test_metrics['type_error_rate']:.4f}")
                
            except Exception as e:
                print(f"  {model_name} failed: {e}")
                self.baseline_results[model_name] = {
                    'test_metrics': {'loss': float('inf'), 'time_rmse': float('inf'), 
                                    'type_error_rate': 1.0, 'num_predictions': 0},
                    'training_time': 0.0,
                    'model_parameters': 0,
                    'error': str(e)
                }
    
    def run_optimization(self):
        """Main optimization loop"""
        print(f"\nStarting hyperparameter optimization with {self.max_trials} trials...")
        
        # Load data
        self.load_data()
        
        # Run baseline models
        self.run_baseline_models()
        
        # Define search space
        search_space = self.define_search_space()
        
        # Run optimization trials
        no_improvement_count = 0
        
        for trial_idx in range(self.max_trials):
            # Sample configuration
            config = self.sample_configuration(search_space)
            
            # Evaluate configuration
            result = self.evaluate_configuration(config, trial_idx)
            
            # Track results
            self.trial_results.append(result)
            
            # Update best configuration
            if result['composite_score'] < self.best_score:
                self.best_score = result['composite_score']
                self.best_config = result
                no_improvement_count = 0
                print(f"  *** NEW BEST SCORE: {self.best_score:.4f} ***")
            else:
                no_improvement_count += 1
            
            # Early stopping
            if no_improvement_count >= self.early_stopping_patience:
                print(f"\nEarly stopping: No improvement for {self.early_stopping_patience} trials")
                break
            
            # Save intermediate results
            if (trial_idx + 1) % 10 == 0:
                self.save_results()
        
        print(f"\nOptimization completed after {len(self.trial_results)} trials")
        print(f"Best composite score: {self.best_score:.4f}")
        print(f"Best configuration: {self.best_config['config']}")
        
        # Save final results
        self.save_results()
        
        # Generate comparison plots
        self.create_analysis_plots()
    
    def save_results(self):
        """Save optimization results to files"""
        results_data = {
            'dataset_name': self.dataset_name,
            'optimization_config': {
                'max_trials': self.max_trials,
                'early_stopping_patience': self.early_stopping_patience,
                'random_seed': self.random_seed,
                'device': self.device
            },
            'best_config': self.best_config,
            'best_score': self.best_score,
            'trial_results': self.trial_results,
            'baseline_results': self.baseline_results,
            'search_space': self.define_search_space()
        }
        
        # Save as JSON
        results_file = os.path.join(self.results_dir, 'hyperopt_results.json')
        with open(results_file, 'w') as f:
            json.dump(results_data, f, indent=4, default=str)
        
        # Save as pickle for easier loading
        pickle_file = os.path.join(self.results_dir, 'hyperopt_results.pkl')
        with open(pickle_file, 'wb') as f:
            pickle.dump(results_data, f)
        
        print(f"Results saved to {results_file}")
    
    def create_analysis_plots(self):
        """Create comprehensive analysis plots"""
        print("\nCreating analysis plots...")
        
        # Filter valid trials
        valid_trials = [r for r in self.trial_results if r['composite_score'] != float('inf')]
        
        if not valid_trials:
            print("No valid trials for plotting")
            return
        
        # Create multiple analysis plots
        self._plot_optimization_progress()
        self._plot_parameter_analysis()
        self._plot_performance_distribution()
        self._plot_best_vs_baselines()
        self._plot_parameter_correlation()
        
        print(f"Analysis plots saved to {self.results_dir}")
    
    def _plot_optimization_progress(self):
        """Plot optimization progress over trials"""
        valid_trials = [r for r in self.trial_results if r['composite_score'] != float('inf')]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Hyperparameter Optimization Progress', fontsize=16)
        
        # 1. Composite score over trials
        ax1 = axes[0, 0]
        scores = [r['composite_score'] for r in valid_trials]
        best_scores = np.minimum.accumulate(scores)
        
        ax1.plot(scores, 'o-', alpha=0.6, label='Trial Score')
        ax1.plot(best_scores, 'r-', linewidth=2, label='Best Score')
        ax1.set_xlabel('Trial')
        ax1.set_ylabel('Composite Score')
        ax1.set_title('Optimization Progress')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Individual metrics over trials
        ax2 = axes[0, 1]
        dev_losses = [r['dev_metrics']['loss'] for r in valid_trials]
        time_rmses = [r['dev_metrics']['time_rmse'] for r in valid_trials]
        type_errors = [r['dev_metrics']['type_error_rate'] for r in valid_trials]
        
        ax2.plot(dev_losses, 'o-', label='Dev Loss', alpha=0.7)
        ax2.plot(time_rmses, 's-', label='Time RMSE', alpha=0.7)
        ax2.plot(type_errors, '^-', label='Type Error Rate', alpha=0.7)
        ax2.set_xlabel('Trial')
        ax2.set_ylabel('Metric Value')
        ax2.set_title('Individual Metrics Progress')
        ax2.legend()
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)
        
        # 3. Training time vs performance
        ax3 = axes[1, 0]
        train_times = [r['training_time'] for r in valid_trials]
        scores = [r['composite_score'] for r in valid_trials]
        
        scatter = ax3.scatter(train_times, scores, c=range(len(valid_trials)), 
                             cmap='viridis', alpha=0.7)
        ax3.set_xlabel('Training Time (seconds)')
        ax3.set_ylabel('Composite Score')
        ax3.set_title('Training Time vs Performance')
        plt.colorbar(scatter, ax=ax3, label='Trial Index')
        ax3.grid(True, alpha=0.3)
        
        # 4. Model size vs performance
        ax4 = axes[1, 1]
        model_sizes = [r['model_parameters'] for r in valid_trials]
        scores = [r['composite_score'] for r in valid_trials]
        
        scatter = ax4.scatter(model_sizes, scores, c=range(len(valid_trials)), 
                             cmap='plasma', alpha=0.7)
        ax4.set_xlabel('Model Parameters')
        ax4.set_ylabel('Composite Score')
        ax4.set_title('Model Size vs Performance')
        ax4.set_xscale('log')
        plt.colorbar(scatter, ax=ax4, label='Trial Index')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'optimization_progress.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_parameter_analysis(self):
        """Plot parameter importance and distributions"""
        valid_trials = [r for r in self.trial_results if r['composite_score'] != float('inf')]
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Hyperparameter Analysis', fontsize=16)
        
        # Extract parameter values and scores
        params = ['hidden_dim', 'num_heads', 'num_layers', 'dropout', 'learning_rate', 'batch_size']
        
        for i, param in enumerate(params):
            ax = axes[i // 3, i % 3]
            
            values = [r['config'][param] for r in valid_trials]
            scores = [r['composite_score'] for r in valid_trials]
            
            # Create box plot for categorical parameters, scatter for continuous
            if param in ['hidden_dim', 'num_heads', 'num_layers', 'batch_size']:
                unique_values = sorted(set(values))
                value_scores = []
                
                for val in unique_values:
                    val_scores = [s for v, s in zip(values, scores) if v == val]
                    value_scores.append(val_scores)
                
                ax.boxplot(value_scores, labels=unique_values)
                ax.set_xlabel(param)
                ax.set_ylabel('Composite Score')
                
            else:
                ax.scatter(values, scores, alpha=0.7)
                ax.set_xlabel(param)
                ax.set_ylabel('Composite Score')
                if param == 'learning_rate':
                    ax.set_xscale('log')
            
            ax.set_title(f'{param} vs Performance')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'parameter_analysis.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_performance_distribution(self):
        """Plot distribution of performance metrics"""
        valid_trials = [r for r in self.trial_results if r['composite_score'] != float('inf')]
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Performance Metrics Distribution', fontsize=16)
        
        # Extract metrics
        dev_losses = [r['dev_metrics']['loss'] for r in valid_trials]
        time_rmses = [r['dev_metrics']['time_rmse'] for r in valid_trials]
        type_errors = [r['dev_metrics']['type_error_rate'] for r in valid_trials]
        composite_scores = [r['composite_score'] for r in valid_trials]
        
        metrics = [dev_losses, time_rmses, type_errors, composite_scores]
        titles = ['Dev Loss', 'Time RMSE', 'Type Error Rate', 'Composite Score']
        
        for i, (metric_values, title) in enumerate(zip(metrics, titles)):
            ax = axes[i // 2, i % 2]
            
            # Histogram
            ax.hist(metric_values, bins=20, alpha=0.7, density=True, edgecolor='black')
            
            # Mark best value
            best_val = min(metric_values)
            ax.axvline(best_val, color='red', linestyle='--', linewidth=2, 
                      label=f'Best: {best_val:.4f}')
            
            ax.set_xlabel(title)
            ax.set_ylabel('Density')
            ax.set_title(f'{title} Distribution')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'performance_distribution.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_best_vs_baselines(self):
        """Compare best SurF configuration with baseline models"""
        if not self.best_config or not self.baseline_results:
            print("No best config or baseline results for comparison")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Best SurF vs Baseline Models', fontsize=16)
        
        # Extract best SurF metrics
        if self.best_config['test_metrics']['num_predictions'] > 0:
            surf_metrics = self.best_config['test_metrics']
        else:
            surf_metrics = self.best_config['dev_metrics']
        
        # Model names and metrics
        models = ['SurF (Best)'] + list(self.baseline_results.keys())
        
        # Performance metrics
        metrics = ['loss', 'time_rmse', 'type_error_rate']
        metric_labels = ['Loss', 'Time RMSE', 'Type Error Rate']
        
        for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
            ax = axes[i]
            
            values = []
            colors = []
            
            # SurF value
            surf_val = surf_metrics[metric]
            values.append(surf_val)
            colors.append('red')
            
            # Baseline values
            for model_name in list(self.baseline_results.keys()):
                baseline_val = self.baseline_results[model_name]['test_metrics'][metric]
                values.append(baseline_val)
                colors.append('blue' if model_name == 'RMTPP' else 'green')
            
            # Create bar plot
            bars = ax.bar(models, values, color=colors, alpha=0.7)
            
            # Add value labels on bars
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                       f'{val:.4f}', ha='center', va='bottom')
            
            ax.set_ylabel(label)
            ax.set_title(f'{label} Comparison')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
            
            # Use log scale for loss if values vary significantly
            if metric == 'loss' and max(values) / min(v for v in values if v > 0) > 10:
                ax.set_yscale('log')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'best_vs_baselines.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_parameter_correlation(self):
        """Plot correlation between parameters and performance"""
        valid_trials = [r for r in self.trial_results if r['composite_score'] != float('inf')]
        
        if len(valid_trials) < 10:
            print("Not enough trials for correlation analysis")
            return
        
        # Extract numerical parameters
        numerical_params = ['hidden_dim', 'num_heads', 'num_layers', 'dropout', 
                           'learning_rate', 'weight_decay', 'batch_size', 'num_epochs']
        
        # Create correlation matrix
        param_data = []
        for param in numerical_params:
            values = [r['config'][param] for r in valid_trials]
            param_data.append(values)
        
        # Add performance metrics
        param_data.append([r['composite_score'] for r in valid_trials])
        param_data.append([r['dev_metrics']['loss'] for r in valid_trials])
        param_data.append([r['dev_metrics']['time_rmse'] for r in valid_trials])
        param_data.append([r['training_time'] for r in valid_trials])
        
        param_names = numerical_params + ['Composite Score', 'Dev Loss', 'Time RMSE', 'Training Time']
        
        # Calculate correlation matrix
        correlation_matrix = np.corrcoef(param_data)
        
        # Create heatmap
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        
        im = ax.imshow(correlation_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        
        # Set ticks and labels
        ax.set_xticks(range(len(param_names)))
        ax.set_yticks(range(len(param_names)))
        ax.set_xticklabels(param_names, rotation=45, ha='right')
        ax.set_yticklabels(param_names)
        
        # Add correlation values
        for i in range(len(param_names)):
            for j in range(len(param_names)):
                text = ax.text(j, i, f'{correlation_matrix[i, j]:.2f}',
                              ha="center", va="center", color="white" if abs(correlation_matrix[i, j]) > 0.5 else "black")
        
        ax.set_title('Parameter Correlation Matrix')
        plt.colorbar(im, ax=ax, label='Correlation Coefficient')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'parameter_correlation.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()


def main():
    """Main function to run hyperparameter optimization"""
    
    # Configuration
    DATASET_NAME = 'retweet'  # Change as needed
    DATA_DIR = 'data'
    MAX_TRIALS = 30  # Adjust based on computational budget
    
    print("SurF Hyperparameter Optimization")
    print("=" * 50)
    print(f"Dataset: {DATASET_NAME}")
    print(f"Maximum trials: {MAX_TRIALS}")
    print("=" * 50)
    
    # Initialize optimizer
    optimizer = HyperparameterOptimizer(
        dataset_name=DATASET_NAME,
        data_dir=DATA_DIR,
        max_trials=MAX_TRIALS,
        early_stopping_patience=8,
        random_seed=42
    )
    
    # Run optimization
    try:
        optimizer.run_optimization()
        
        # Print summary
        print("\n" + "="*60)
        print("HYPERPARAMETER OPTIMIZATION COMPLETED")
        print("="*60)
        
        if optimizer.best_config:
            print(f"Best composite score: {optimizer.best_score:.4f}")
            print(f"Total trials completed: {len(optimizer.trial_results)}")
            
            # Print best configuration
            print("\nBest Configuration:")
            for param, value in optimizer.best_config['config'].items():
                print(f"  {param}: {value}")
            
            # Print best performance metrics
            if optimizer.best_config['test_metrics']['num_predictions'] > 0:
                metrics = optimizer.best_config['test_metrics']
                print(f"\nBest Test Performance:")
            else:
                metrics = optimizer.best_config['dev_metrics']
                print(f"\nBest Dev Performance:")
            
            print(f"  Loss: {metrics['loss']:.4f}")
            print(f"  Time RMSE: {metrics['time_rmse']:.4f}")
            print(f"  Type Accuracy: {metrics['type_accuracy']:.4f}")
            print(f"  Type Error Rate: {metrics['type_error_rate']:.4f}")
            
            # Compare with baselines
            print(f"\nComparison with Baselines:")
            for model_name, results in optimizer.baseline_results.items():
                if 'error' not in results:
                    baseline_metrics = results['test_metrics']
                    print(f"  {model_name}:")
                    print(f"    Loss: {baseline_metrics['loss']:.4f}")
                    print(f"    Time RMSE: {baseline_metrics['time_rmse']:.4f}")
                    print(f"    Type Error Rate: {baseline_metrics['type_error_rate']:.4f}")
                else:
                    print(f"  {model_name}: Failed ({results['error']})")
            
            # Save best model configuration for future use
            best_config_file = os.path.join(optimizer.results_dir, 'best_surf_config.json')
            with open(best_config_file, 'w') as f:
                json.dump(optimizer.best_config, f, indent=4, default=str)
            
            print(f"\nResults and plots saved to: {optimizer.results_dir}")
            print(f"Best configuration saved to: {best_config_file}")
            
        else:
            print("No successful trials completed!")
            
    except KeyboardInterrupt:
        print("\nOptimization interrupted by user")
        if optimizer.trial_results:
            optimizer.save_results()
            print(f"Partial results saved to: {optimizer.results_dir}")
            
    except Exception as e:
        print(f"\nOptimization failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()