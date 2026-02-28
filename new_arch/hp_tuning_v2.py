import sys

sys.path.append('../../')

import optuna
import torch
import matplotlib.pyplot as plt
import hydra
from data import MultiDomainTPPDataLoader, EventSequence
from model import SurFModel
from trainer import SurFTrainer
from typing import Dict, List, Tuple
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
        self.finetune_info = cfg.data.finetune_info
        self.device = cfg.device

        self.trial_results = []

        print("DEVICE:", self.device)

        if not os.path.exists(self.cfg.hp_opt_dir):
            os.makedirs(self.cfg.hp_opt_dir, exist_ok=True)


    def choose_params(self, trial: optuna.Trial) -> Dict:
        self.float_space = self.cfg.float_search_space
        self.categorical_space = self.cfg.categorical_search_space

        params = {
            "lr": trial.suggest_categorical("lr", self.categorical_space.lr),
            "mask_prob": trial.suggest_categorical("mask_prob", self.categorical_space.mask_prob),
            "backbone_lr_factor": trial.suggest_float("backbone_lr_factor", **self.float_space.backbone_lr_factor),
            "forecast_loss_weight": trial.suggest_float("forecast_loss_weight", **self.float_space.forecast_loss_weight),
            # "type_loss_weight": trial.suggest_float("type_loss_weight", **self.float_space.type_loss_weight),
            # "forecast_loss_weight": trial.suggest_float("forecast_loss_weight", **self.float_space.forecast_loss_weight),
        }

        if params["lr"] == 0.001:
            params["batch_size"] = 128
        elif params["lr"] == 0.0005:
            params["batch_size"] = 256
        elif params["lr"] == 0.0001:
            params["batch_size"] = 512
        else:
            params["batch_size"] = 128
        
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
        with open(self.cfg.pretrain_config_path, 'r') as f:
            pretrain_config = json.load(f)

        model = SurFModel(
            num_types=self.loader.max_event_types + 1, # +1 for EOS token
            time_embedding_dim=pretrain_config['time_embedding_dim'],
            type_embedding_dim=pretrain_config['type_embedding_dim'],
            pred_net_hidden_dim=pretrain_config['pred_net_hidden_dim'],
            transformer_ff_dim=pretrain_config['transformer_ff_dim'],
            transformer_layers=pretrain_config['transformer_layers'],
            transformer_heads=pretrain_config['transformer_heads'],
            dropout=pretrain_config['dropout'],
            epsilon=pretrain_config['epsilon'],
            num_mix_components=pretrain_config.get('num_mix_components', 6),
            use_conformer=pretrain_config.get('use_conformer', False),
            conformer_kernel_size=pretrain_config.get('conformer_kernel_size', 31),
        )

        pretrain_state_dict = torch.load(self.cfg.pretrained_model_path, map_location=self.device)
        model.load_state_dict(pretrain_state_dict, strict=False)
        
        
        # Initialize trainer
        trainer_cfg = {
            'type_loss_weight': opt_params['type_loss_weight'],
            'forecast_loss_weight': opt_params['forecast_loss_weight'],
            'mask_prob': opt_params['mask_prob'],
            'loss_type': opt_params['loss_type'],
            'lambda_func_form': opt_params['lambda_func_form'],
            'results_dir': str(trial_dir)
        }
        # make trainer_cfg a DictConfig
        trainer_cfg = OmegaConf.create(trainer_cfg)
        trainer = SurFTrainer(model, self.loader, self.device, trainer_cfg, do_weight_init=False)

        finetune_metrics = trainer.finetune_on_domain(self.finetune_info.domain, opt_params['num_epochs'], opt_params['batch_size'], opt_params['lr'], opt_params['backbone_lr_factor'], opt_params['patience'],                            
                                          early_stopping_min_epochs=opt_params['early_stopping_min_epochs'], perform_early_stopping=opt_params['perform_early_stopping'], warmup_start_factor=opt_params['warmup_start_factor'], 
                                          warmup_end_factor=opt_params['warmup_end_factor'], warmup_total_iters=opt_params['warmup_total_iters'], min_lr=opt_params['min_lr'])
        
        # Load best model for final evaluation
        model.load_state_dict(torch.load(os.path.join(trial_dir, f"finetuned_{self.finetune_info.domain}.pth"), 
                                        map_location=self.device))

        val_metrics = trainer.evaluate([self.finetune_info.domain], 'dev', opt_params['batch_size'])
        best_dev_loss = val_metrics['loss']

        test_metrics = trainer.evaluate([self.finetune_info.domain], 'test', opt_params['batch_size'])
        
        # Check if we got valid test metrics
        if test_metrics['num_predictions'] == 0:
            print(f"    ERROR: No predictions made during evaluation!")
            return float('inf')
        
        ###################### Forecasting evaluation ######################

        sequences = self.loader.get_domain_data(self.finetune_info.domain, 'dev')

        sequences = [seq for seq in sequences if seq.length >= self.finetune_info.min_seq_len]
        context_seqs, forecast_seqs = self.split_sequence_for_forecasting(sequences, context_size = self.finetune_info.context_size)

        for i in range(len(context_seqs)):
            context_seqs[i].types = [context_seqs[i].types[j] + self.loader.starting_type_index_per_domain[self.finetune_info.domain] for j in range(len(context_seqs[i].types))]
            context_seqs[i].types = [0] + context_seqs[i].types
            context_seqs[i].times = [0.0] + context_seqs[i].times
            context_seqs[i].inter_times = [0.0] + context_seqs[i].inter_times

        model.eval()
        horizon = self.finetune_info.forecast_horizon
        pred_forecast_seqs = model.forecast_sequence(context_seqs, horizon)

        for i, seq in enumerate(pred_forecast_seqs):
            if seq.length > forecast_seqs[i].length:
                pred_forecast_seqs[i] = EventSequence(events = seq.events[:forecast_seqs[i].length])
            elif seq.length < forecast_seqs[i].length:
                forecast_seqs[i] = EventSequence(events = forecast_seqs[i].events[:seq.length])

        for i in range(len(forecast_seqs)):
            forecast_seqs[i].types = [forecast_seqs[i].types[j] + self.loader.starting_type_index_per_domain[self.finetune_info.domain] for j in range(len(forecast_seqs[i].types))]

        inter_time_mae = self.inter_time_forecasts(context_seqs, forecast_seqs, pred_forecast_seqs, horizon, trial_dir)

        # Store trial results
        trial_result = {
            'trial_number': trial.number,
            'params': opt_params,
            'test_metrics': test_metrics,
            'val_metrics': val_metrics,
            'model_size': sum(p.numel() for p in model.parameters()),
            'training_epochs': finetune_metrics['epochs'][-1],
            'best_dev_loss': best_dev_loss,
            'inter_time_mae': inter_time_mae
        }
        
        self.trial_results.append(trial_result)
        
        # Save individual trial result
        with open(os.path.join(trial_dir, "trial_result.json"), 'w') as f:
            json.dump(trial_result, f, indent=4, default=str)

        self.plot_losses({'train': finetune_metrics['train_loss'], 'val': finetune_metrics['dev_loss']}, trial.number)
        
        return inter_time_mae
    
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

    def inter_time_forecasts(self, context_seqs: List[EventSequence],
                            gt_seqs: List[EventSequence], 
                         forecasted_seqs: List[EventSequence],
                         max_horizon: int, save_dir: str
                        ) -> Dict:
        
        weights = self.finetune_info.inter_time_mae_weights
        if sum(weights) != 1.0:
            raise ValueError("Weights must sum to 1.0")
        if len(weights) != max_horizon:
            raise ValueError("Length of weights must be equal to max_horizon")

        total_mae_time_per_horizon = [0.0 for _ in range(max_horizon)]
        total_mse_time_per_horizon = [0.0 for _ in range(max_horizon)]
        total_type_accuracy_per_horizon = [0.0 for _ in range(max_horizon)]
        total_inter_time_mae_per_horizon = [0.0 for _ in range(max_horizon)]
        total_inter_time_mse_per_horizon = [0.0 for _ in range(max_horizon)]
        
        counts_per_horizon = [0 for _ in range(max_horizon)]
        num_sequences = 0

        for i, seq in enumerate(context_seqs):
            min_length = min(forecasted_seqs[i].length, gt_seqs[i].length, max_horizon)
            if min_length > 0:
                num_sequences += 1
                
                time_errors = torch.abs(torch.tensor(forecasted_seqs[i].times[:min_length]) - torch.tensor(gt_seqs[i].times[:min_length]))
                mse_errors = (torch.tensor(forecasted_seqs[i].times[:min_length]) - torch.tensor(gt_seqs[i].times[:min_length]))**2
                inter_time_errors = torch.abs(torch.tensor(forecasted_seqs[i].inter_times[:min_length]) - torch.tensor(gt_seqs[i].inter_times[:min_length]))
                inter_time_mse_errors = (torch.tensor(forecasted_seqs[i].inter_times[:min_length]) - torch.tensor(gt_seqs[i].inter_times[:min_length]))**2
                correct_types = torch.tensor([forecasted_seqs[i].types[j] == gt_seqs[i].types[j]
                                    for j in range(min_length)], dtype=torch.float32)
                
                for h in range(min_length):
                    total_mae_time_per_horizon[h] += time_errors[h].item()
                    total_mse_time_per_horizon[h] += mse_errors[h].item()
                    total_type_accuracy_per_horizon[h] += correct_types[h].item()
                    total_inter_time_mae_per_horizon[h] += inter_time_errors[h].item()
                    total_inter_time_mse_per_horizon[h] += inter_time_mse_errors[h].item()
                    counts_per_horizon[h] += 1
        
        analysis_path = os.path.join(save_dir, "forecasting_results.json")
        with open(analysis_path, 'w') as f:
            json.dump({
                'mae_time_per_horizon': [total_mae_time_per_horizon[h] / (counts_per_horizon[h]) if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)],
                'rmse_time_per_horizon': [(total_mse_time_per_horizon[h] / (counts_per_horizon[h])) ** 0.5 if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)],
                'mae_inter_time_per_horizon': [total_inter_time_mae_per_horizon[h] / (counts_per_horizon[h]) if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)],
                'rmse_inter_time_per_horizon': [(total_inter_time_mse_per_horizon[h] / (counts_per_horizon[h])) ** 0.5 if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)],
                'type_acc_per_horizon': [total_type_accuracy_per_horizon[h] / (counts_per_horizon[h]) if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)],
                'counts_per_horizon': counts_per_horizon,
                'n_seqs': num_sequences
            }, f, indent=4)

        mae_inter_time_per_horizon = [total_inter_time_mae_per_horizon[h] / (counts_per_horizon[h]) if counts_per_horizon[h] > 0 else 0.0 for h in range(max_horizon)]
        mae_inter_time_per_horizon = [mae * weight for mae, weight in zip(mae_inter_time_per_horizon, weights)]
        return sum(mae_inter_time_per_horizon)
    
    def split_sequence_for_forecasting(self, sequences: List[EventSequence], context_size: int) -> Tuple[EventSequence, EventSequence]:
        """Split sequence into context (observed) and forecast (to predict) portions"""
        context_seqs = []
        forecast_seqs = []
        
        for sequence in sequences:
            
            split_idx = context_size
            forecast_events = sequence.events[split_idx:]
            forecast_seq = EventSequence(forecast_events, observation_window=sequence.T)
            context_events = sequence.events[:split_idx]
            context_seq = EventSequence(context_events, observation_window=sequence.times[split_idx - 1])
            context_seqs.append(context_seq)
            forecast_seqs.append(forecast_seq)

        return context_seqs, forecast_seqs

@hydra.main(version_base=None, config_path=".", config_name="hp_tuning_config_v2.yaml")
def main(cfg):

    optimizer = SurFOptimizer(cfg)
    optimizer.optimize()


if __name__ == "__main__":
    main()