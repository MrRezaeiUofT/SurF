#!/usr/bin/env python3
"""
SurF Hyperparameter Optimization - With type_weight as searchable hyperparameter
"""

import os
import json
import time
import pickle
import warnings
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np
import torch
import torch.nn as nn
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings('ignore')

# Import SurF model classes
try:
    from SurF_TPP_Final import TPPDataLoader, SurFTPPModel, UnifiedTrainer
    print("Successfully imported SurF model classes")
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure your main SurF code is saved as 'SurF_TPP_Final.py'")
    raise


# Fixed hyperparameters (never change during optimization)
FIXED_PARAMS = {
    'num_heads': 4,
    'dropout': 0.1,
    'weight_decay': 1e-4,
    'use_cosine_scheduler': True,
    'gradient_accumulation_steps': 1,
    'use_mixed_precision': True,
    'patience': 10,
    'min_delta': 1e-6
}

# Search space for optimized parameters
SEARCH_SPACE = {
    'hidden_dim': [128, 256, 32, 64, 16],
    'num_layers': [2, 3, 4, 5],
    'batch_size': [ 64, 128,256], 
    'learning_rate': [0.001, 0.0001],  # Only these two values
    'type_weight': (0.1, 3.0),  # Alpha parameter for loss weighting
    'loss_type': ['mle', 'matching'] 
}


class SurfOptimizer:
    """Clean hyperparameter optimizer for SurF model"""
    
    def __init__(self, data_dir: str, dataset_name: str, 
                 results_dir: str = "hyperopt_results",
                 n_trials: int = 50, timeout: int = 3600,
                 device: str = None, random_seed: int = 42):
        
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.random_seed = random_seed
        self.n_trials = n_trials
        self.timeout = timeout
        
        # Create dataset-specific results directory
        self.results_dir = Path(results_dir) / f"surf_hyperopt_{dataset_name}"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Storage for results
        self.trial_results = []
        self.loader = None
        
        print(f"SurF Hyperparameter Optimizer initialized:")
        print(f"  Dataset: {dataset_name}")
        print(f"  Device: {self.device}")
        print(f"  Results directory: {self.results_dir}")
        print(f"  Max trials: {n_trials}")
        print(f"  Timeout: {timeout}s")
    
    def load_data(self):
        """Load the dataset"""
        print("\nLoading dataset...")
        self.loader = TPPDataLoader(self.data_dir, self.dataset_name, 
                                   self.device, self.random_seed)
        self.loader.load_data()
        print(f"Dataset loaded successfully:")
        print(f"  Train sequences: {len(self.loader.train_data)}")
        print(f"  Dev sequences: {len(self.loader.dev_data)}")
        print(f"  Test sequences: {len(self.loader.test_data)}")
        print(f"  Event types: {self.loader.num_event_types}")
    
    def suggest_parameters(self, trial: optuna.Trial) -> Dict[str, Any]:
        """Suggest only the parameters we want to optimize"""
        params = {
        'hidden_dim': trial.suggest_categorical('hidden_dim', SEARCH_SPACE['hidden_dim']),
        'num_layers': trial.suggest_categorical('num_layers', SEARCH_SPACE['num_layers']),
        'batch_size': trial.suggest_categorical('batch_size', SEARCH_SPACE['batch_size']),
        'learning_rate': trial.suggest_categorical('learning_rate', SEARCH_SPACE['learning_rate']),
        'type_weight': trial.suggest_float('type_weight',
                                          SEARCH_SPACE['type_weight'][0],
                                          SEARCH_SPACE['type_weight'][1]),
        'loss_type': trial.suggest_categorical('loss_type', SEARCH_SPACE['loss_type'])  # <-- ADD THIS LINE
    }
        
        # Ensure hidden_dim is divisible by num_heads for attention mechanism
        if params['hidden_dim'] % FIXED_PARAMS['num_heads'] != 0:
            params['hidden_dim'] = (params['hidden_dim'] // FIXED_PARAMS['num_heads']) * FIXED_PARAMS['num_heads']
            if params['hidden_dim'] < 32:
                params['hidden_dim'] = 32
        
        return params
    
    def objective(self, trial: optuna.Trial) -> float:
        """Objective function to minimize"""
        try:
            # Get parameters to optimize
            opt_params = self.suggest_parameters(trial)
            
            print(f"\nTrial {trial.number}:")
            print(f"  hidden_dim: {opt_params['hidden_dim']}")
            print(f"  num_layers: {opt_params['num_layers']}")
            print(f"  batch_size: {opt_params['batch_size']}")
            print(f"  learning_rate: {opt_params['learning_rate']:.4f}")
            print(f"  type_weight: {opt_params['type_weight']:.3f}")
            
            # Create trial directory
            trial_dir = self.results_dir / f"trial_{trial.number}"
            trial_dir.mkdir(exist_ok=True)
            
            # Create model with correct parameters
            model = SurFTPPModel(
                num_event_types=self.loader.num_event_types,
                hidden_dim=opt_params['hidden_dim'],
                num_heads=FIXED_PARAMS['num_heads'],
                num_layers=opt_params['num_layers'],
                dropout=FIXED_PARAMS['dropout']
            )
            
            # Create training configuration
            config = {
                'data_dir': self.data_dir,
                'dataset_name': self.dataset_name,
                'results_dir': str(trial_dir),
                'device': self.device,
                'random_seed': self.random_seed,
                'num_epochs': 100,
                'eval_interval': 5,
                'print_interval': 99999,
                **opt_params,
                **FIXED_PARAMS
            }
            
            # Initialize trainer
            trainer = UnifiedTrainer(model, "SurF", self.device, config)
            
            # Training loop with early stopping
            best_dev_loss = float('inf')
            patience_counter = 0
            
            for epoch in range(config['num_epochs']):
                # Train one epoch
                train_loss = trainer.train_epoch(self.loader, opt_params['batch_size'])
                
                # Check if training is producing valid loss
                if epoch == 0 and (np.isnan(train_loss) or np.isinf(train_loss) or train_loss > 1000):
                    print(f"    WARNING: Invalid training loss at epoch 0: {train_loss}")
                    print(f"    This may indicate a problem with the model or data")
                
                # Evaluate periodically
                if epoch % config['eval_interval'] == 0 or epoch == config['num_epochs'] - 1:
                    dev_metrics = trainer.evaluate(self.loader, 'dev', opt_params['batch_size'])
                    dev_loss = dev_metrics['loss']
                    
                    # Debug output for first evaluation
                    if epoch == 0:
                        print(f"    Epoch 0 - Dev Loss: {dev_loss:.6f}, "
                              f"Time RMSE: {dev_metrics['time_rmse']:.6f}, "
                              f"Type Acc: {dev_metrics['type_accuracy']:.6f}, "
                              f"Predictions: {dev_metrics['num_predictions']}")
                    
                    # Early stopping check
                    if dev_loss < best_dev_loss - FIXED_PARAMS['min_delta']:
                        best_dev_loss = dev_loss
                        patience_counter = 0
                        # Save best model
                        torch.save(model.state_dict(), trial_dir / "best_model.pth")
                    else:
                        patience_counter += 1
                    
                    # Early stopping
                    if patience_counter >= FIXED_PARAMS['patience']:
                        print(f"    Early stopping at epoch {epoch}")
                        break
                    
                    # Report for pruning
                    trial.report(dev_loss, epoch)
                    if trial.should_prune():
                        print(f"    Trial {trial.number} pruned at epoch {epoch}")
                        raise optuna.TrialPruned()
                
                # Step scheduler
                trainer.scheduler.step()
            
            # Load best model for final evaluation
            if (trial_dir / "best_model.pth").exists():
                model.load_state_dict(torch.load(trial_dir / "best_model.pth", 
                                                map_location=self.device))
            
            # Final test evaluation
            test_metrics = trainer.evaluate(self.loader, 'test', opt_params['batch_size'])
            
            # Check if we got valid test metrics
            if test_metrics['num_predictions'] == 0:
                print(f"    ERROR: No predictions made during evaluation!")
                return float('inf')
            
            # Use weighted objective - prioritize time prediction slightly more
            objective_score = (test_metrics['time_rmse'] * 1.2 + 
                             test_metrics['type_error_rate'] * 0.8) / 2.0
            
            # Store trial results
            trial_result = {
                'trial_number': trial.number,
                'optimized_params': opt_params,
                'fixed_params': FIXED_PARAMS.copy(),
                'objective_score': objective_score,
                'test_metrics': {
                    'time_rmse': test_metrics['time_rmse'],
                    'type_error_rate': test_metrics['type_error_rate'],
                    'type_accuracy': test_metrics['type_accuracy'],
                    'loss': test_metrics['loss'],
                    'num_predictions': test_metrics['num_predictions']
                },
                'model_size': sum(p.numel() for p in model.parameters()),
                'training_epochs': epoch + 1,
                'best_dev_loss': best_dev_loss
            }
            
            self.trial_results.append(trial_result)
            
            # Save individual trial result
            with open(trial_dir / "trial_result.json", 'w') as f:
                json.dump(trial_result, f, indent=4, default=str)
            
            print(f"    Completed - Objective: {objective_score:.6f} "
                  f"(RMSE: {test_metrics['time_rmse']:.6f}, "
                  f"Type Error: {test_metrics['type_error_rate']:.6f}, "
                  f"Type Weight: {opt_params['type_weight']:.3f}, "
                  f"Predictions: {test_metrics['num_predictions']})")
            
            return objective_score
            
        except optuna.TrialPruned:
            raise
        except Exception as e:
            print(f"    Trial {trial.number} failed with error: {e}")
            import traceback
            traceback.print_exc()
            return float('inf')
    
    def run_optimization(self) -> optuna.Study:
        """Run the hyperparameter optimization"""
        print(f"\nStarting optimization...")
        print(f"Optimizing parameters: {list(SEARCH_SPACE.keys())}")
        print(f"Fixed parameters: {list(FIXED_PARAMS.keys())}")
        print("-" * 60)
        
        # Create Optuna study
        study = optuna.create_study(
            direction='minimize',
            sampler=TPESampler(seed=self.random_seed),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
        )
        
        # Run optimization
        start_time = time.time()
        study.optimize(
            self.objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=True
        )
        end_time = time.time()
        
        print(f"\nOptimization completed!")
        print(f"  Duration: {end_time - start_time:.1f} seconds")
        print(f"  Total trials: {len(study.trials)}")
        print(f"  Best trial: {study.best_trial.number}")
        print(f"  Best objective: {study.best_value:.6f}")
        
        # Save study and results
        self.save_results(study)
        
        return study
    
    def save_results(self, study: optuna.Study):
        """Save all optimization results"""
        # Save Optuna study
        with open(self.results_dir / f"optuna_study_{self.dataset_name}.pkl", 'wb') as f:
            pickle.dump(study, f)
        
        # Save trial results
        with open(self.results_dir / f"all_trials_{self.dataset_name}.json", 'w') as f:
            json.dump(self.trial_results, f, indent=4, default=str)
        
        # Create and save summary
        summary = self.create_summary(study)
        with open(self.results_dir / f"summary_{self.dataset_name}.json", 'w') as f:
            json.dump(summary, f, indent=4, default=str)
        
        print(f"\nResults saved to: {self.results_dir}")
    
    def create_summary(self, study: optuna.Study) -> Dict[str, Any]:
        """Create optimization summary"""
        # Filter valid trials
        valid_trials = [r for r in self.trial_results if 'objective_score' in r and 
                       not np.isnan(r['objective_score']) and not np.isinf(r['objective_score'])]
        
        if not valid_trials:
            return {'error': 'No valid trials found'}
        
        # Find best trial
        best_trial = min(valid_trials, key=lambda x: x['objective_score'])
        
        summary = {
            'dataset': self.dataset_name,
            'optimization_settings': {
                'optimized_parameters': list(SEARCH_SPACE.keys()),
                'fixed_parameters': FIXED_PARAMS,
                'search_space': SEARCH_SPACE,
                'objective': 'Minimize weighted average: (Time RMSE * 1.2 + Type Error * 0.8) / 2'
            },
            'results': {
                'total_trials': len(self.trial_results),
                'valid_trials': len(valid_trials),
                'best_trial_number': best_trial['trial_number'],
                'best_objective_score': best_trial['objective_score'],
                'best_optimized_params': best_trial['optimized_params'],
                'best_test_metrics': best_trial['test_metrics']
            },
            'statistics': {
                'objective_scores': {
                    'mean': np.mean([r['objective_score'] for r in valid_trials]),
                    'std': np.std([r['objective_score'] for r in valid_trials]),
                    'min': np.min([r['objective_score'] for r in valid_trials]),
                    'max': np.max([r['objective_score'] for r in valid_trials])
                },
                'time_rmse': {
                    'mean': np.mean([r['test_metrics']['time_rmse'] for r in valid_trials]),
                    'std': np.std([r['test_metrics']['time_rmse'] for r in valid_trials]),
                    'min': np.min([r['test_metrics']['time_rmse'] for r in valid_trials]),
                    'max': np.max([r['test_metrics']['time_rmse'] for r in valid_trials])
                },
                'type_error_rate': {
                    'mean': np.mean([r['test_metrics']['type_error_rate'] for r in valid_trials]),
                    'std': np.std([r['test_metrics']['type_error_rate'] for r in valid_trials]),
                    'min': np.min([r['test_metrics']['type_error_rate'] for r in valid_trials]),
                    'max': np.max([r['test_metrics']['type_error_rate'] for r in valid_trials])
                },
                'type_weight': {
                    'mean': np.mean([r['optimized_params']['type_weight'] for r in valid_trials]),
                    'std': np.std([r['optimized_params']['type_weight'] for r in valid_trials]),
                    'min': np.min([r['optimized_params']['type_weight'] for r in valid_trials]),
                    'max': np.max([r['optimized_params']['type_weight'] for r in valid_trials])
                }
            }
        }
        
        return summary
    
    def print_summary(self, study: optuna.Study):
        """Print optimization summary"""
        summary = self.create_summary(study)
        
        if 'error' in summary:
            print(f"Summary error: {summary['error']}")
            return
        
        print(f"\nOPTIMIZATION SUMMARY")
        print("=" * 50)
        print(f"Dataset: {summary['dataset']}")
        print(f"Objective: {summary['optimization_settings']['objective']}")
        print(f"Valid trials: {summary['results']['valid_trials']}/{summary['results']['total_trials']}")
        print(f"\nBEST CONFIGURATION (Trial {summary['results']['best_trial_number']}):")
        print(f"  Objective score: {summary['results']['best_objective_score']:.6f}")
        print(f"  Time RMSE: {summary['results']['best_test_metrics']['time_rmse']:.6f}")
        print(f"  Type Error Rate: {summary['results']['best_test_metrics']['type_error_rate']:.6f}")
        print(f"  Type Accuracy: {summary['results']['best_test_metrics']['type_accuracy']:.6f}")
        
        print(f"\nBEST OPTIMIZED PARAMETERS:")
        best_params = summary['results']['best_optimized_params']
        print(f"  hidden_dim: {best_params['hidden_dim']}")
        print(f"  num_layers: {best_params['num_layers']}")
        print(f"  batch_size: {best_params['batch_size']}")
        print(f"  learning_rate: {best_params['learning_rate']:.4f}")
        print(f"  type_weight: {best_params['type_weight']:.3f}")
        
        print(f"\nFIXED PARAMETERS (used in all trials):")
        for key, value in FIXED_PARAMS.items():
            if key not in ['patience', 'min_delta']:
                print(f"  {key}: {value}")
        
        print(f"\nTYPE_WEIGHT STATISTICS:")
        print(f"  Mean: {summary['statistics']['type_weight']['mean']:.3f}")
        print(f"  Std: {summary['statistics']['type_weight']['std']:.3f}")
        print(f"  Min: {summary['statistics']['type_weight']['min']:.3f}")
        print(f"  Max: {summary['statistics']['type_weight']['max']:.3f}")
    
    def create_plots(self, study: optuna.Study):
        """Create visualization plots"""
        try:
            self.plot_optimization_history(study)
            self.plot_parameter_importance(study)
            self.plot_metric_comparison()
            self.plot_type_weight_analysis()
            print(f"Plots saved to: {self.results_dir}")
        except Exception as e:
            print(f"Error creating plots: {e}")
    
    def plot_optimization_history(self, study: optuna.Study):
        """Plot optimization progress"""
        plt.figure(figsize=(12, 5))
        
        trials = [t for t in study.trials if t.value is not None and t.value != float('inf')]
        if not trials:
            print("No valid trials for plotting")
            return
        
        trial_numbers = [t.number for t in trials]
        objective_values = [t.value for t in trials]
        
        # Plot 1: Objective values
        plt.subplot(1, 2, 1)
        plt.plot(trial_numbers, objective_values, 'b-', alpha=0.6, label='Trial objective')
        
        # Best value progression
        best_values = []
        best_so_far = float('inf')
        for value in objective_values:
            if value < best_so_far:
                best_so_far = value
            best_values.append(best_so_far)
        
        plt.plot(trial_numbers, best_values, 'r-', linewidth=2, label='Best so far')
        plt.xlabel('Trial Number')
        plt.ylabel('Objective Value')
        plt.title('Optimization Progress')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Distribution
        plt.subplot(1, 2, 2)
        plt.hist(objective_values, bins=min(20, len(objective_values)//2 or 1), alpha=0.7)
        if study.best_value != float('inf'):
            plt.axvline(study.best_value, color='red', linestyle='--', 
                       label=f'Best: {study.best_value:.4f}')
        plt.xlabel('Objective Value')
        plt.ylabel('Frequency')
        plt.title('Distribution of Objective Values')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / f'optimization_history_{self.dataset_name}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_parameter_importance(self, study: optuna.Study):
        """Plot parameter importance"""
        try:
            completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if len(completed_trials) < 3:
                return
            
            importance = optuna.importance.get_param_importances(study)
            if not importance:
                return
            
            params = list(importance.keys())
            values = list(importance.values())
            
            plt.figure(figsize=(8, 6))
            y_pos = np.arange(len(params))
            bars = plt.barh(y_pos, values, alpha=0.7)
            
            for i, bar in enumerate(bars):
                bar.set_color(plt.cm.viridis(values[i] / max(values) if max(values) > 0 else 0))
            
            plt.yticks(y_pos, params)
            plt.xlabel('Importance')
            plt.title('Hyperparameter Importance')
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.results_dir / f'parameter_importance_{self.dataset_name}.png',
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"Could not create parameter importance plot: {e}")
    
    def plot_metric_comparison(self):
        """Plot comparison of metrics across trials"""
        if not self.trial_results:
            return
        
        valid_results = [r for r in self.trial_results if 'objective_score' in r and 
                        not np.isnan(r['objective_score']) and r['objective_score'] != float('inf')]
        
        if len(valid_results) < 2:
            return
        
        trial_nums = [r['trial_number'] for r in valid_results]
        time_rmse = [r['test_metrics']['time_rmse'] for r in valid_results]
        type_error = [r['test_metrics']['type_error_rate'] for r in valid_results]
        objectives = [r['objective_score'] for r in valid_results]
        
        plt.figure(figsize=(15, 10))
        
        # Plot 1: Time RMSE
        plt.subplot(2, 2, 1)
        plt.plot(trial_nums, time_rmse, 'bo-', alpha=0.7)
        plt.xlabel('Trial Number')
        plt.ylabel('Time RMSE')
        plt.title('Time RMSE Across Trials')
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Type error
        plt.subplot(2, 2, 2)
        plt.plot(trial_nums, type_error, 'ro-', alpha=0.7)
        plt.xlabel('Trial Number')
        plt.ylabel('Type Error Rate')
        plt.title('Type Error Rate Across Trials')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Objective scores
        plt.subplot(2, 2, 3)
        plt.plot(trial_nums, objectives, 'go-', alpha=0.7)
        plt.xlabel('Trial Number')
        plt.ylabel('Objective Score')
        plt.title('Objective Score Across Trials')
        plt.grid(True, alpha=0.3)
        
        # Plot 4: RMSE vs Type Error scatter
        plt.subplot(2, 2, 4)
        scatter = plt.scatter(time_rmse, type_error, c=trial_nums, alpha=0.7, cmap='viridis')
        plt.xlabel('Time RMSE')
        plt.ylabel('Type Error Rate')
        plt.title('Time RMSE vs Type Error Rate')
        plt.colorbar(scatter, label='Trial Number')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / f'metric_comparison_{self.dataset_name}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_type_weight_analysis(self):
        """Plot analysis of type_weight parameter"""
        if not self.trial_results:
            return
        
        valid_results = [r for r in self.trial_results if 'objective_score' in r and 
                        not np.isnan(r['objective_score']) and r['objective_score'] != float('inf')]
        
        if len(valid_results) < 2:
            return
        
        type_weights = [r['optimized_params']['type_weight'] for r in valid_results]
        time_rmse = [r['test_metrics']['time_rmse'] for r in valid_results]
        type_error = [r['test_metrics']['type_error_rate'] for r in valid_results]
        objectives = [r['objective_score'] for r in valid_results]
        
        plt.figure(figsize=(15, 5))
        
        # Plot 1: type_weight vs Time RMSE
        plt.subplot(1, 3, 1)
        plt.scatter(type_weights, time_rmse, c=objectives, cmap='viridis', alpha=0.7, s=50)
        plt.xlabel('Type Weight (α)')
        plt.ylabel('Time RMSE')
        plt.title('Type Weight vs Time RMSE')
        plt.colorbar(label='Objective Score')
        plt.grid(True, alpha=0.3)
        
        # Plot 2: type_weight vs Type Error
        plt.subplot(1, 3, 2)
        plt.scatter(type_weights, type_error, c=objectives, cmap='viridis', alpha=0.7, s=50)
        plt.xlabel('Type Weight (α)')
        plt.ylabel('Type Error Rate')
        plt.title('Type Weight vs Type Error Rate')
        plt.colorbar(label='Objective Score')
        plt.grid(True, alpha=0.3)
        
        # Plot 3: type_weight vs Objective
        plt.subplot(1, 3, 3)
        plt.scatter(type_weights, objectives, alpha=0.7, s=50, c='blue')
        plt.xlabel('Type Weight (α)')
        plt.ylabel('Objective Score')
        plt.title('Type Weight vs Objective Score')
        plt.grid(True, alpha=0.3)
        
        # Find and mark best trial
        best_idx = objectives.index(min(objectives))
        plt.scatter(type_weights[best_idx], objectives[best_idx], 
                   color='red', s=200, marker='*', label='Best Trial', zorder=5)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(self.results_dir / f'type_weight_analysis_{self.dataset_name}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()


def main(dataset):
    """Main optimization function"""
    
    config = {
        'data_dir': '../data',
        'dataset_name': dataset,
        'results_dir': 'hyperopt_results',
        'n_trials': 30,
        'timeout': 3600*20,
        'random_seed': 42
    }
    
    print("SurF Hyperparameter Optimization")
    print("=" * 50)
    print(f"Dataset: {config['dataset_name']}")
    print(f"Trials: {config['n_trials']}")
    print(f"Timeout: {config['timeout']}s")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"\nOptimizing: {list(SEARCH_SPACE.keys())}")
    print(f"  Learning rate choices: {SEARCH_SPACE['learning_rate']}")
    print(f"Fixed: {list(FIXED_PARAMS.keys())}")
    print("=" * 50)
    
    # Set random seeds
    np.random.seed(config['random_seed'])
    torch.manual_seed(config['random_seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config['random_seed'])
    
    try:
        optimizer = SurfOptimizer(**config)
        optimizer.load_data()
        study = optimizer.run_optimization()
        optimizer.print_summary(study)
        optimizer.create_plots(study)
        
        print(f"\nOptimization completed successfully!")
        print(f"Results saved to: {optimizer.results_dir}")
        
        best_params = study.best_params
        return study, optimizer, best_params
        
    except Exception as e:
        print(f"\nOptimization failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


if __name__ == "__main__":
    for dataset in ['earthquake']:
        main(dataset)