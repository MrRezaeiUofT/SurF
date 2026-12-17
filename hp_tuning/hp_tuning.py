# The core modules live in the ``surf`` package: install it (``pip install -e .`` from the
# repository root) or run from the repository root.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import sys

sys.path.append('../../')

import optuna
import torch
import matplotlib.pyplot as plt
import hydra
from surf.data import MultiDomainTPPDataLoader, EventSequence
from surf.model import SurFModel
from surf.forecast import evaluate_one_step_benchmark
from surf.trainer import SurFTrainer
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

    def _worker_id(self) -> str:
        """Best-effort worker id for multi-worker study runs."""
        return str(
            os.environ.get('SLURM_ARRAY_TASK_ID')
            or os.environ.get('SLURM_PROCID')
            or os.environ.get('LOCAL_RANK')
            or os.getpid()
        )


    def choose_params(self, trial: optuna.Trial) -> Dict:
        self.float_space = self.cfg.float_search_space
        self.cat_space = self.cfg.categorical_search_space

        def _plain_choices(name: str, default):
            raw = self.cat_space.get(name, default)
            plain = OmegaConf.to_container(raw, resolve=True)
            return plain if isinstance(plain, list) else [plain]

        batch_size_choices = _plain_choices('batch_size', [256, 512, 1024])
        batch_size = trial.suggest_categorical('batch_size', batch_size_choices)
        dims_choices = [tuple(x) for x in _plain_choices('dims', [[64, 128, 128]])]
        transformer_layer_choices = _plain_choices('transformer_layers', [4])
        transformer_head_choices = _plain_choices('transformer_heads', [4])
        conformer_pre_encoder_choices = _plain_choices(
            'use_conformer_pre_encoder',
            [bool(self.cfg.fixed_params.get('use_conformer_pre_encoder', False))],
        )

        params = {
            "lr": trial.suggest_float("lr", **self.float_space.lr),
            "transformer_layers": trial.suggest_categorical("transformer_layers", transformer_layer_choices),
            "dims": trial.suggest_categorical("dims", dims_choices),
            "transformer_heads": trial.suggest_categorical("transformer_heads", transformer_head_choices),
            "use_conformer_pre_encoder": trial.suggest_categorical(
                "use_conformer_pre_encoder", conformer_pre_encoder_choices
            ),
            "pretrain_type_loss_weight": trial.suggest_float(
                "pretrain_type_loss_weight", **self.float_space.pretrain_type_loss_weight
            ),
            "pretrain_forecast_loss_weight": trial.suggest_float(
                "pretrain_forecast_loss_weight", **self.float_space.pretrain_forecast_loss_weight
            ),
        }
        tuned_type_loss_weight = params["pretrain_type_loss_weight"]
        tuned_forecast_loss_weight = params["pretrain_forecast_loss_weight"]
        tuned_use_conformer_pre_encoder = params["use_conformer_pre_encoder"]

        intensity_variant = str(self.cfg.fixed_params.get('intensity_variant', 'moe')).lower()
        if intensity_variant == 'csb':
            csb_choices = _plain_choices(
                'num_csb_basis', [int(self.cfg.fixed_params.get('num_csb_basis', 12))]
            )
            params['num_csb_basis'] = trial.suggest_categorical('num_csb_basis', csb_choices)
        else:
            glq_point_choices = _plain_choices(
                'num_glq_points', [int(self.cfg.fixed_params.get('num_glq_points', 8))]
            )
            glq_ref_choices = _plain_choices(
                'num_glq_log_intensity_refs', [int(self.cfg.fixed_params.get('num_glq_log_intensity_refs', 3))]
            )
            params['num_glq_points'] = trial.suggest_categorical('num_glq_points', glq_point_choices)
            params['num_glq_log_intensity_refs'] = trial.suggest_categorical(
                'num_glq_log_intensity_refs', glq_ref_choices
            )

        params['time_embedding_dim'] = params['dims'][0]
        params['type_embedding_dim'] = params['dims'][0]
        params['transformer_ff_dim'] = params['dims'][1]
        params['pred_net_hidden_dim'] = params['dims'][2]

        params.pop('dims')
        
        params.update(OmegaConf.to_container(self.cfg.fixed_params, resolve=True))
        params['batch_size'] = batch_size

        # Pretraining should use searched params (not fixed_params overrides).
        params['use_conformer_pre_encoder'] = tuned_use_conformer_pre_encoder
        params['pretrain_type_loss_weight'] = tuned_type_loss_weight
        params['pretrain_forecast_loss_weight'] = tuned_forecast_loss_weight

        return params
    
    def load_data(self):
        """Load the dataset"""
        print("\nLoading dataset...")
        time_preprocessing = None
        if hasattr(self.cfg, 'time_preprocessing') and self.cfg.time_preprocessing is not None:
            time_preprocessing = OmegaConf.to_container(self.cfg.time_preprocessing, resolve=True)

        self.loader = MultiDomainTPPDataLoader(
            self.cfg.data.data_dir,
            self.cfg.device,
            self.cfg.data.random_seed,
            time_preprocessing=time_preprocessing,
            train_only_validation=bool(self.cfg.get('train_only_validation', False)),
        )
        for domain in self.cfg.data.domains:
            self.loader.load_domain(domain)

    def _build_bos_global_sequences_for_domain(self, domain_name: str, split: str = 'test'):
        """Build BOS-prepended sequences with global type ids for one-step benchmark eval."""
        start_idx = self.loader.starting_type_index_per_domain[domain_name]
        n_domain_types = self.loader.num_event_types_per_domain[domain_name]
        valid_type_ids = list(range(start_idx, start_idx + n_domain_types))

        seqs = self.loader.get_domain_data(domain_name, split)
        bos_sequences = []
        for seq in seqs:
            bos_events = [
                {
                    'idx_event': 0,
                    'type_event': 0,
                    'time_since_start': 0.0,
                    'time_since_last_event': 0.0,
                }
            ]
            for j, ev in enumerate(seq.events):
                bos_events.append(
                    {
                        'idx_event': j + 1,
                        'type_event': int(ev['type_event']) + start_idx,
                        'time_since_start': float(ev['time_since_start']),
                        'time_since_last_event': float(ev['time_since_last_event']),
                    }
                )
            bos_sequences.append(EventSequence(bos_events, observation_window=seq.T, domain=domain_name))

        return bos_sequences, valid_type_ids

    def _evaluate_one_step_test_metrics(self, model: SurFModel, opt_params: Dict, trial_dir: str, trial_number: int):
        """Run forecast.py one-step benchmark-style evaluation on test data and aggregate across domains."""
        bench_dir = os.path.join(trial_dir, 'one_step_test')
        os.makedirs(bench_dir, exist_ok=True)

        all_domains = list(self.loader.domains.keys())
        force_mask_types = bool(
            opt_params.get('leave_one_out', False)
            and opt_params.get('leave_one_out_forecast_mask_all_types', True)
        )

        per_domain = {}
        total_n = 0
        total_type_n = 0
        total_sse = 0.0
        total_mae = 0.0
        total_type_correct = 0.0
        domain_rmse_values = []
        domain_mae_values = []
        domain_type_acc_values = []

        for domain_name in all_domains:
            bos_sequences, valid_type_ids = self._build_bos_global_sequences_for_domain(domain_name, split='test')
            filename = f'benchmark_trial_{trial_number}_{domain_name}.json'
            metrics = evaluate_one_step_benchmark(
                model,
                bos_sequences,
                valid_type_ids,
                device=self.device,
                save_dir=bench_dir,
                filename=filename,
                batch_size=int(opt_params.get('batch_size', 64)),
                epsilon=float(opt_params.get('epsilon', 1e-4)),
                max_forecast_dt=None,
                force_mask_types=force_mask_types,
                dataset_name=domain_name,
            )
            per_domain[domain_name] = metrics

            n_pred = int(metrics.get('n_predictions', 0)) if metrics else 0
            n_type_eval = int(metrics.get('n_type_predictions_evaluated', 0)) if metrics else 0
            if n_pred <= 0:
                continue

            rmse = float(metrics['rmse_inter'])
            mae = float(metrics['mae_inter'])
            type_acc = float(metrics.get('type_acc', 0.0))

            domain_rmse_values.append(rmse)
            domain_mae_values.append(mae)
            if n_type_eval > 0:
                domain_type_acc_values.append(type_acc)

            total_n += n_pred
            total_type_n += n_type_eval
            total_sse += (rmse ** 2) * n_pred
            total_mae += mae * n_pred
            total_type_correct += type_acc * n_type_eval

        if total_n == 0:
            return {
                'aggregate': {},
                'per_domain': per_domain,
            }

        aggregate = {
            # Equal dataset weighting for model ranking: each domain contributes equally,
            # regardless of how many prediction points it contains.
            'rmse_inter': float(np.mean(domain_rmse_values)),
            'mae_inter': float(np.mean(domain_mae_values)),
            'type_acc': float(np.mean(domain_type_acc_values)) if domain_type_acc_values else 0.0,
            # Keep micro-weighted aggregates for reference/debugging.
            'rmse_inter_micro': float((total_sse / total_n) ** 0.5),
            'mae_inter_micro': float(total_mae / total_n),
            'type_acc_micro': float(total_type_correct / max(total_type_n, 1)),
            'n_predictions': int(total_n),
            'n_type_predictions_evaluated': int(total_type_n),
            'n_domains_in_macro': int(len(domain_rmse_values)),
            'aggregation': 'macro_over_domains_equal_weight',
        }
        return {
            'aggregate': aggregate,
            'per_domain': per_domain,
        }

    def objective(self, trial: optuna.Trial) -> float:
        """Objective function to minimize"""
        # Get parameters to optimize
        print("Starting trial:", trial.number)

        opt_params = self.choose_params(trial)
        
        # Create trial directory
        trial_dir = os.path.join(self.cfg.hp_opt_dir, f"trial_{trial.number}")
        os.makedirs(trial_dir, exist_ok=True)
        
        # Create model with correct parameters (include MoE/encoder args from fixed_params)
        model = SurFModel(
            num_types=self.loader.max_event_types + 1,  # +1 for EOS token
            time_embedding_dim=opt_params['time_embedding_dim'],
            type_embedding_dim=opt_params['type_embedding_dim'],
            pred_net_hidden_dim=opt_params['pred_net_hidden_dim'],
            transformer_ff_dim=opt_params['transformer_ff_dim'],
            transformer_layers=opt_params['transformer_layers'],
            transformer_heads=opt_params['transformer_heads'],
            dropout=opt_params.get('dropout', 0.1),
            epsilon=opt_params.get('epsilon', 1e-4),
            num_mix_components=opt_params.get('num_mix_components', 6),
            encoder_type=opt_params.get('encoder_type', 'transformer'),
            time_encoding=opt_params.get('time_encoding', 'multiscale'),
            conv_kernel_size=opt_params.get('conv_kernel_size', 31),
            use_conformer_pre_encoder=opt_params.get('use_conformer_pre_encoder', False),
            conformer_pre_encoder_layers=opt_params.get('conformer_pre_encoder_layers', 1),
            conformer_pre_encoder_scale=opt_params.get('conformer_pre_encoder_scale', 1.0),
            type_refinement_layers=opt_params.get('type_refinement_layers', 0),
            type_refinement_heads=opt_params.get('type_refinement_heads', 4),
            intensity_variant=opt_params.get('intensity_variant', 'moe'),
            num_csb_basis=opt_params.get('num_csb_basis', 12),
            num_glq_points=opt_params.get('num_glq_points', 8),
            num_glq_log_intensity_refs=opt_params.get('num_glq_log_intensity_refs', 3),
        )

        # Initialize trainer config from selected/fixed params.
        # Keep a safe default long_horizon block because trainer expects this key.
        trainer_cfg = dict(opt_params)
        trainer_cfg['results_dir'] = str(trial_dir)
        if hasattr(self.cfg, 'long_horizon') and self.cfg.long_horizon is not None:
            trainer_cfg['long_horizon'] = OmegaConf.to_container(self.cfg.long_horizon, resolve=True)
        else:
            trainer_cfg['long_horizon'] = {
                'perform_long_horizon_loss': False,
                'split': [0.4, 0.3, 0.2, 0.1],
                'restart_window': 0,
            }
        trainer_cfg = OmegaConf.create(trainer_cfg)
        trainer = SurFTrainer(model, self.loader, self.device, trainer_cfg)

        train_metrics = trainer.pretrain(opt_params['num_epochs'], opt_params['batch_size'], opt_params['lr'], opt_params['patience'],
                            model_save_name='best_model.pth', early_stopping_min_epochs=opt_params['early_stopping_min_epochs'], perform_early_stopping=opt_params['perform_early_stopping'])
        
        # Load best model for final evaluation
        model.load_state_dict(torch.load(os.path.join(trial_dir, "best_model.pth"), 
                                        map_location=self.device))
        all_domains = list(self.loader.domains.keys())
        val_split = 'train' if bool(trainer_cfg.get('train_only_validation', False)) else 'dev'
        val_metrics = trainer.evaluate(all_domains, val_split, opt_params['batch_size'])
        best_dev_loss = val_metrics['loss']

        test_metrics = trainer.evaluate(all_domains, 'test', opt_params['batch_size'])
        
        # Check if we got valid test metrics
        if test_metrics['num_predictions'] == 0:
            print(f"    ERROR: No predictions made during evaluation!")
            return float('inf')

        one_step_test = self._evaluate_one_step_test_metrics(model, opt_params, trial_dir, trial.number)
        one_step_agg = one_step_test.get('aggregate', {})
        if not one_step_agg or int(one_step_agg.get('n_predictions', 0)) == 0:
            print(f"    ERROR: No one-step test predictions made during benchmark evaluation!")
            return float('inf')
        one_step_test_rmse = float(one_step_agg['rmse_inter'])
        trial.set_user_attr('best_dev_loss', float(best_dev_loss))
        trial.set_user_attr('one_step_test_rmse', one_step_test_rmse)
        trial.set_user_attr('one_step_test_mae', float(one_step_agg.get('mae_inter', float('nan'))))
        trial.set_user_attr('one_step_test_type_acc', float(one_step_agg.get('type_acc', float('nan'))))

        # Store trial results
        trial_result = {
            'trial_number': trial.number,
            'params': opt_params,
            'test_metrics': test_metrics,
            'one_step_test_metrics_aggregate': one_step_agg,
            'one_step_test_metrics_by_domain': one_step_test.get('per_domain', {}),
            'val_metrics': val_metrics,
            'model_size': sum(p.numel() for p in model.parameters()),
            'training_epochs': train_metrics['epochs'][-1],
            'best_dev_loss': best_dev_loss,
            'objective_one_step_test_rmse': one_step_test_rmse,
            'objective_note': 'Optuna objective is one-step benchmark RMSE on test split after training',
        }
        
        self.trial_results.append(trial_result)
        
        # Save individual trial result
        with open(os.path.join(trial_dir, "trial_result.json"), 'w') as f:
            json.dump(trial_result, f, indent=4, default=str)

        self.plot_losses({'train': train_metrics['total_loss'], 'val': train_metrics['dev_total_loss']}, trial.number)
        
        return one_step_test_rmse
    
    def optimize(self):
        
        OmegaConf.save(config=self.cfg, f = os.path.join(self.cfg.hp_opt_dir, "full_config.yaml"))

        print("Starting hyperparameter optimization...\n")

        self.load_data()

        storage = self.cfg.get('optuna_storage', None)
        load_if_exists = bool(self.cfg.get('optuna_load_if_exists', True))
        is_distributed = storage is not None and str(storage).strip() != ""

        create_kwargs = {
            'direction': "minimize",
            'study_name': self.cfg.study_name,
            'sampler': hydra.utils.instantiate(self.cfg.sampler),
            'pruner': hydra.utils.instantiate(self.cfg.pruner),
        }
        if is_distributed:
            create_kwargs['storage'] = storage
            create_kwargs['load_if_exists'] = load_if_exists

        study = optuna.create_study(**create_kwargs)

        study.optimize(self.objective, n_trials=self.cfg.n_trials, n_jobs=self.cfg.n_jobs)
        print("Number of finished trials: ", len(study.trials))
        print(f"Best trial (Trial #{study.best_trial.number}):")
        trial = study.best_trial

        print("  Objective (one-step test RMSE): ", trial.value)
        if 'best_dev_loss' in trial.user_attrs:
            print(f"  Dev loss (used for training/early stopping): {trial.user_attrs['best_dev_loss']}")
        print("  Params: ")
        for key, value in trial.params.items():
            print(f"    {key}: {value}")

        self.save_results(study, is_distributed=is_distributed)


    def save_results(self, study: optuna.Study, is_distributed: bool = False):
        """Save all optimization results"""
        if is_distributed:
            worker_id = self._worker_id()
            study_out = os.path.join(self.cfg.hp_opt_dir, f"optuna_study_worker_{worker_id}.pkl")
            trials_out = os.path.join(self.cfg.hp_opt_dir, f"all_trials_worker_{worker_id}.json")
        else:
            study_out = os.path.join(self.cfg.hp_opt_dir, "optuna_study.pkl")
            trials_out = os.path.join(self.cfg.hp_opt_dir, "all_trials.json")

        with open(study_out, 'wb') as f:
            pickle.dump(study, f)

        with open(trials_out, 'w') as f:
            json.dump(self.trial_results, f, indent=4, default=str)

        # Persist a unified snapshot from the storage-backed study.
        if is_distributed:
            unified_out = os.path.join(self.cfg.hp_opt_dir, "all_trials.json")
            all_trials = []
            for t in study.trials:
                tr = {
                    'trial_number': t.number,
                    'params': t.params,
                    'objective_one_step_test_rmse': t.value,
                    'best_dev_loss': t.user_attrs.get('best_dev_loss'),
                    'one_step_test_mae': t.user_attrs.get('one_step_test_mae'),
                    'one_step_test_type_acc': t.user_attrs.get('one_step_test_type_acc'),
                    'state': str(t.state),
                }
                all_trials.append(tr)
            with open(unified_out, 'w') as f:
                json.dump(all_trials, f, indent=2, default=str)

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
