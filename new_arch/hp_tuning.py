import sys

sys.path.append('../../')

import optuna
import torch
import matplotlib.pyplot as plt
import hydra
from data import MultiDomainTPPDataLoader, EventSequence
from model import SurFModel
from trainer import SurFTrainer
from typing import Dict
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
import torch.nn.functional as F
import os
import numpy as np
import logging
import pickle
import json


class SurFOptimizer():

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.device = cfg.device

        self.trial_results = []

        print("DEVICE:", self.device)

        if not os.path.exists(self.cfg.hp_opt_dir):
            os.makedirs(self.cfg.hp_opt_dir, exist_ok=True)


    def choose_params(self, trial: optuna.Trial) -> Dict:
        self.float_space = self.cfg.float_search_space
        self.cat_space = self.cfg.categorical_search_space

        params = {
            "lr": trial.suggest_float("lr", **self.float_space.lr),
            "transformer_layers": trial.suggest_categorical("transformer_layers", self.cat_space.transformer_layers),
            "dims": trial.suggest_categorical("dims", self.cat_space.dims),
            "transformer_heads": trial.suggest_categorical("transformer_heads", self.cat_space.transformer_heads),
            "dropout": trial.suggest_float("dropout", **self.float_space.dropout),
            "weight_decay": trial.suggest_float("weight_decay", **self.float_space.weight_decay),
            # "type_loss_weight": trial.suggest_float("type_loss_weight", **self.float_space.type_loss_weight),
            # "forecast_loss_weight": trial.suggest_float("forecast_loss_weight", **self.float_space.forecast_loss_weight),
        }

        params['time_embedding_dim'] = params['dims'][0]
        params['type_embedding_dim'] = params['dims'][0]
        params['transformer_ff_dim'] = params['dims'][1]
        params['pred_net_hidden_dim'] = params['dims'][2]

        params.pop('dims')
        
        params.update(OmegaConf.to_container(self.cfg.fixed_params, resolve=True))

        return params
    
    def load_data(self):
        """Load the dataset"""
        print("\nLoading dataset...")
        self.loader = MultiDomainTPPDataLoader(self.cfg.data.data_dir, self.cfg.device, self.cfg.data.random_seed)
        for domain in self.cfg.data.domains:
            self.loader.load_domain(domain)

    def objective(self, trial: optuna.Trial) -> float:
        """Objective function to minimize"""
        # Get parameters to optimize
        print("Starting trial:", trial.number)

        opt_params = self.choose_params(trial)
        
        # Create trial directory
        trial_dir = os.path.join(self.cfg.hp_opt_dir, f"trial_{trial.number}")
        os.makedirs(trial_dir, exist_ok=True)
        
        # Create model with correct parameters
        model = SurFModel(
            num_types=self.loader.max_event_types + 1, # +1 for EOS token
            time_embedding_dim=opt_params['time_embedding_dim'],
            type_embedding_dim=opt_params['type_embedding_dim'],
            pred_net_hidden_dim=opt_params['pred_net_hidden_dim'],
            transformer_ff_dim=opt_params['transformer_ff_dim'],
            transformer_layers=opt_params['transformer_layers'],
            transformer_heads=opt_params['transformer_heads'],
            dropout=opt_params['dropout']
        )
        
        
        # Initialize trainer
        trainer_cfg = {
            'weight_decay': opt_params['weight_decay'],
            'type_loss_weight': opt_params['type_loss_weight'],
            'forecast_loss_weight': opt_params['forecast_loss_weight'],
            'mask_prob': opt_params['mask_prob'],
            'loss_type': opt_params['loss_type'],
            'lambda_func_form': opt_params['lambda_func_form'],
            'results_dir': str(trial_dir)
        }
        # make trainer_cfg a DictConfig
        trainer_cfg = OmegaConf.create(trainer_cfg)
        trainer = SurFTrainer(model, self.loader, self.device, trainer_cfg)

        train_metrics = trainer.pretrain(opt_params['num_epochs'], opt_params['batch_size'], opt_params['lr'], opt_params['patience'],
                            model_save_name='best_model.pth', early_stopping_min_epochs=opt_params['early_stopping_min_epochs'], perform_early_stopping=opt_params['perform_early_stopping'])
        
        # Load best model for final evaluation
        model.load_state_dict(torch.load(os.path.join(trial_dir, "best_model.pth"), 
                                        map_location=self.device))
        all_domains = list(self.loader.domains.keys())
        val_metrics = trainer.evaluate(all_domains, 'dev', opt_params['batch_size'])
        best_dev_loss = val_metrics['loss']

        test_metrics = trainer.evaluate(all_domains, 'test', opt_params['batch_size'])
        
        # Check if we got valid test metrics
        if test_metrics['num_predictions'] == 0:
            print(f"    ERROR: No predictions made during evaluation!")
            return float('inf')

        # Store trial results
        trial_result = {
            'trial_number': trial.number,
            'params': opt_params,
            'test_metrics': test_metrics,
            'val_metrics': val_metrics,
            'model_size': sum(p.numel() for p in model.parameters()),
            'training_epochs': train_metrics['epochs'][-1],
            'best_dev_loss': best_dev_loss
        }
        
        self.trial_results.append(trial_result)
        
        # Save individual trial result
        with open(os.path.join(trial_dir, "trial_result.json"), 'w') as f:
            json.dump(trial_result, f, indent=4, default=str)

        self.plot_losses({'train': train_metrics['total_loss'], 'val': train_metrics['dev_total_loss']}, trial.number)
        
        return best_dev_loss
    
    def optimize(self):
        
        OmegaConf.save(config=self.cfg, f = os.path.join(self.cfg.hp_opt_dir, "full_config.yaml"))

        print("Starting hyperparameter optimization...\n")

        self.load_data()

        study = optuna.create_study(direction="minimize", study_name=self.cfg.study_name,
                                    sampler= hydra.utils.instantiate(self.cfg.sampler),
                                    pruner= hydra.utils.instantiate(self.cfg.pruner))

        study.optimize(self.objective, n_trials=self.cfg.n_trials, n_jobs=self.cfg.n_jobs)
        print("Number of finished trials: ", len(study.trials))
        print(f"Best trial (Trial #{study.best_trial.number}):")
        trial = study.best_trial

        print("  Value: ", trial.value)
        print("  Params: ")
        for key, value in trial.params.items():
            print(f"    {key}: {value}")

        self.save_results(study)


    def save_results(self, study: optuna.Study):
        """Save all optimization results"""
        # Save Optuna study
        with open(os.path.join(self.cfg.hp_opt_dir, f"optuna_study.pkl"), 'wb') as f:
            pickle.dump(study, f)
        
        # Save trial results
        with open(os.path.join(self.cfg.hp_opt_dir, f"all_trials.json"), 'w') as f:
            json.dump(self.trial_results, f, indent=4, default=str)

        print(f"\nResults saved to: {self.cfg.hp_opt_dir}")

    def plot_losses(self, losses_dict, trial_id):

        plt.close('all')
        plt.figure(figsize=(10, 6))

        for dataset, losses in losses_dict.items():
            plt.plot(losses, label=f'{dataset} Loss')
        
        plt.xlabel('Iterations')
        plt.ylabel('Loss')
        plt.title(f'Loss over Iterations')
        plt.legend()
        plt.grid()
        plt.savefig(os.path.join(self.cfg.hp_opt_dir, f"trial_{trial_id}", f"loss_plot.png"))

@hydra.main(version_base=None, config_path=".", config_name="hp_tuning_config")
def main(cfg):

    optimizer = SurFOptimizer(cfg)
    optimizer.optimize()


if __name__ == "__main__":
    main()
