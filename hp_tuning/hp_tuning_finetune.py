# The core modules live in the ``surf`` package: install it (``pip install -e .`` from the
# repository root) or run from the repository root.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), ".."))
import sys

sys.path.append('../../')

import json
import os
import pickle
from typing import Any, Dict

import hydra
import numpy as np
import optuna
import torch
from surf.data import MultiDomainTPPDataLoader, EventSequence
from surf.forecast import evaluate_one_step_benchmark
from surf.model import SurFModel, load_surf_state_dict_compatible
from omegaconf import DictConfig, OmegaConf
from surf.trainer import SurFTrainer


class SurFFinetuneOptimizer:
    """Optuna tuner for fine-tuning only.

    This tuner keeps model architecture fixed and only searches:
            - learning rate
            - batch size
            - patience
            - finetune time loss weight
            - finetune type loss weight
            - finetune forecast loss weight
    """

    MODEL_PARAM_KEYS = {
        'time_embedding_dim',
        'type_embedding_dim',
        'pred_net_hidden_dim',
        'transformer_ff_dim',
        'transformer_layers',
        'transformer_heads',
        'dropout',
        'epsilon',
        'num_mix_components',
        'encoder_type',
        'time_encoding',
        'conv_kernel_size',
        'use_conformer_pre_encoder',
        'conformer_pre_encoder_layers',
        'conformer_pre_encoder_scale',
        'type_refinement_layers',
        'type_refinement_heads',
        'intensity_variant',
        'num_csb_basis',
        'num_glq_points',
        'num_glq_log_intensity_refs',
    }

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.device = cfg.device
        self.trial_results = []
        self.finetune_domain = str(cfg.get('finetune_domain', 'taxi'))

        os.makedirs(self.cfg.hp_opt_dir, exist_ok=True)

        self.pretrained_trial_params = self._load_pretrained_trial_params()
        self.fixed_model_params = self._build_model_params()

    def _load_pretrained_trial_params(self) -> Dict[str, Any]:
        trial_result_path = self.cfg.get('pretrained_trial_result')
        if not trial_result_path:
            return {}

        if not os.path.exists(trial_result_path):
            raise FileNotFoundError(
                f"pretrained_trial_result does not exist: {trial_result_path}"
            )

        with open(trial_result_path, 'r') as f:
            trial_result = json.load(f)

        params = trial_result.get('params')
        if not isinstance(params, dict):
            raise ValueError(
                f"Invalid trial result file (missing dict 'params'): {trial_result_path}"
            )
        return params

    def _build_model_params(self) -> Dict[str, Any]:
        fixed = self.cfg.get('fixed_model_params')
        model_params = OmegaConf.to_container(fixed, resolve=True) if fixed is not None else {}

        for key in self.MODEL_PARAM_KEYS:
            if key in self.pretrained_trial_params:
                model_params[key] = self.pretrained_trial_params[key]

        return model_params

    def choose_params(self, trial: optuna.Trial) -> Dict[str, Any]:
        float_space = self.cfg.float_search_space
        cat_space = self.cfg.get('categorical_search_space')
        if cat_space is not None:
            batch_size_choices = cat_space.get('batch_size', [256, 512, 1024])
            patience_choices = cat_space.get('patience', [20, 30, 40])
        else:
            batch_size_choices = [256, 512, 1024]
            patience_choices = [20, 30, 40]

        return {
            'lr': trial.suggest_float('lr', **float_space.lr),
            'batch_size': trial.suggest_categorical('batch_size', batch_size_choices),
            'patience': trial.suggest_categorical('patience', patience_choices),
            'finetune_time_loss_weight': trial.suggest_float(
                'finetune_time_loss_weight', **float_space.finetune_time_loss_weight
            ),
            'finetune_type_loss_weight': trial.suggest_float(
                'finetune_type_loss_weight', **float_space.finetune_type_loss_weight
            ),
            'finetune_forecast_loss_weight': trial.suggest_float(
                'finetune_forecast_loss_weight', **float_space.finetune_forecast_loss_weight
            ),
        }

    def load_data(self):
        time_preprocessing = None
        if hasattr(self.cfg, 'time_preprocessing') and self.cfg.time_preprocessing is not None:
            time_preprocessing = OmegaConf.to_container(self.cfg.time_preprocessing, resolve=True)

        train_only_validation = False
        fixed_trainer_params = self.cfg.get('fixed_trainer_params')
        if fixed_trainer_params is not None:
            train_only_validation = bool(fixed_trainer_params.get('train_only_validation', False))

        self.loader = MultiDomainTPPDataLoader(
            self.cfg.data.data_dir,
            self.cfg.device,
            self.cfg.data.random_seed,
            time_preprocessing=time_preprocessing,
            train_only_validation=train_only_validation,
        )
        for domain in self.cfg.data.domains:
            self.loader.load_domain(domain)

        if self.finetune_domain not in self.loader.domains:
            loaded = sorted(list(self.loader.domains.keys()))
            raise ValueError(
                f"finetune_domain '{self.finetune_domain}' was not loaded. Loaded domains: {loaded}"
            )

    def _create_model(self) -> SurFModel:
        p = self.fixed_model_params
        return SurFModel(
            num_types=self.loader.max_event_types + 1,
            time_embedding_dim=int(p['time_embedding_dim']),
            type_embedding_dim=int(p['type_embedding_dim']),
            pred_net_hidden_dim=int(p['pred_net_hidden_dim']),
            transformer_ff_dim=int(p['transformer_ff_dim']),
            transformer_layers=int(p['transformer_layers']),
            transformer_heads=int(p['transformer_heads']),
            dropout=float(p.get('dropout', 0.1)),
            epsilon=float(p.get('epsilon', 1e-4)),
            num_mix_components=int(p.get('num_mix_components', 6)),
            encoder_type=str(p.get('encoder_type', 'transformer')),
            time_encoding=str(p.get('time_encoding', 'multiscale')),
            conv_kernel_size=int(p.get('conv_kernel_size', 31)),
            use_conformer_pre_encoder=bool(p.get('use_conformer_pre_encoder', False)),
            conformer_pre_encoder_layers=int(p.get('conformer_pre_encoder_layers', 1)),
            conformer_pre_encoder_scale=float(p.get('conformer_pre_encoder_scale', 1.0)),
            type_refinement_layers=int(p.get('type_refinement_layers', 0)),
            type_refinement_heads=int(p.get('type_refinement_heads', 4)),
            intensity_variant=str(p.get('intensity_variant', 'moe')),
            num_csb_basis=int(p.get('num_csb_basis', 12)),
            num_glq_points=int(p.get('num_glq_points', 8)),
            num_glq_log_intensity_refs=int(p.get('num_glq_log_intensity_refs', 3)),
        )

    def _prepare_trial_pretrained_checkpoint(self, model: SurFModel, trial_dir: str) -> Dict[str, Any]:
        source_ckpt = str(self.cfg.pretrained_checkpoint)
        if not os.path.exists(source_ckpt):
            raise FileNotFoundError(f"pretrained checkpoint not found: {source_ckpt}")

        state = torch.load(source_ckpt, map_location=self.device)
        if isinstance(state, dict) and 'state_dict' in state and isinstance(state['state_dict'], dict):
            state = state['state_dict']

        loaded, skipped, missing = load_surf_state_dict_compatible(model, state)

        total = len(model.state_dict())
        loaded_ratio = loaded / max(total, 1)
        min_ratio = float(self.cfg.get('min_pretrained_key_match_ratio', 0.95))
        if loaded_ratio < min_ratio:
            raise RuntimeError(
                f"Pretrained checkpoint is incompatible with model params: "
                f"loaded {loaded}/{total} ({loaded_ratio:.2%}), required >= {min_ratio:.2%}."
            )

        trial_pretrain_path = os.path.join(trial_dir, 'pretrained_foundation.pth')
        torch.save(model.state_dict(), trial_pretrain_path)

        return {
            'source_checkpoint': source_ckpt,
            'trial_checkpoint': trial_pretrain_path,
            'loaded_keys': loaded,
            'total_keys': total,
            'loaded_ratio': loaded_ratio,
            'skipped_keys': len(skipped),
            'missing_keys': len(missing),
        }

    def _build_trainer_cfg(self, opt_params: Dict[str, float], trial_dir: str) -> DictConfig:
        fixed_trainer = self.cfg.get('fixed_trainer_params')
        trainer_cfg = OmegaConf.to_container(fixed_trainer, resolve=True) if fixed_trainer is not None else {}

        trainer_cfg['results_dir'] = str(trial_dir)
        # weight_decay is fixed for finetune HPO (not searched by Optuna).
        trainer_cfg['weight_decay'] = float(trainer_cfg.get('weight_decay', 0.0))

        if 'long_horizon' not in trainer_cfg:
            trainer_cfg['long_horizon'] = {
                'perform_long_horizon_loss': False,
                'split': [0.4, 0.3, 0.2, 0.1],
                'restart_window': 0,
            }

        # Finetune tuning is single-domain; keep config scalar and map to trainer's
        # per-domain keys expected by SurFTrainer.
        tuned_time_w = float(
            opt_params.get(
                'finetune_time_loss_weight',
                trainer_cfg.get('finetune_time_loss_weight', 1.0),
            )
        )
        tuned_forecast_w = float(
            opt_params.get(
                'finetune_forecast_loss_weight',
                trainer_cfg.get('finetune_forecast_loss_weight', 1.0),
            )
        )
        tuned_type_w = float(
            opt_params.get(
                'finetune_type_loss_weight',
                trainer_cfg.get('finetune_type_loss_weight', 1.0),
            )
        )
        trainer_cfg['finetune_forecast_loss_weight_per_domain'] = {
            self.finetune_domain: tuned_forecast_w,
        }
        trainer_cfg['finetune_type_loss_weight_per_domain'] = {
            self.finetune_domain: tuned_type_w,
        }
        trainer_cfg['finetune_time_loss_weight'] = tuned_time_w
        trainer_cfg.pop('finetune_forecast_loss_weight', None)
        trainer_cfg.pop('finetune_type_loss_weight', None)

        if 'variance_loss_weight' not in trainer_cfg:
            raise KeyError("fixed_trainer_params.variance_loss_weight is required")

        return OmegaConf.create(trainer_cfg)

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

    def _evaluate_one_step_test_metrics(
        self,
        model: SurFModel,
        domain_name: str,
        trial_dir: str,
        trial_number: int,
        opt_params: Dict[str, float],
    ) -> Dict[str, Any]:
        """Run forecast.py one-step benchmark-style evaluation on test data for finetune domain."""
        bench_dir = os.path.join(trial_dir, 'one_step_test')
        os.makedirs(bench_dir, exist_ok=True)

        bos_sequences, valid_type_ids = self._build_bos_global_sequences_for_domain(domain_name, split='test')
        metrics = evaluate_one_step_benchmark(
            model,
            bos_sequences,
            valid_type_ids,
            device=self.device,
            save_dir=bench_dir,
            filename=f'benchmark_trial_{trial_number}_{domain_name}.json',
            batch_size=int(opt_params.get('batch_size', 64)),
            epsilon=float(self.fixed_model_params.get('epsilon', 1e-4)),
            max_forecast_dt=None,
            force_mask_types=False,
            dataset_name=domain_name,
        )
        return metrics if metrics is not None else {}

    def objective(self, trial: optuna.Trial) -> float:
        opt_params = self.choose_params(trial)

        trial_dir = os.path.join(self.cfg.hp_opt_dir, f'trial_{trial.number}')
        os.makedirs(trial_dir, exist_ok=True)

        model = self._create_model()
        checkpoint_info = self._prepare_trial_pretrained_checkpoint(model, trial_dir)

        trainer_cfg = self._build_trainer_cfg(opt_params, trial_dir)
        trainer = SurFTrainer(model, self.loader, self.device, trainer_cfg)

        domain_metrics = {}
        finetune_cfg = self.cfg.finetune
        finetune_batch_size = int(opt_params['batch_size'])
        eval_batch_size = finetune_batch_size

        domain_name = self.finetune_domain
        trainer.finetune_on_domain(
            domain_name=domain_name,
            num_epochs=int(finetune_cfg.num_epochs),
            batch_size=finetune_batch_size,
            learning_rate=float(opt_params['lr']),
            patience=int(opt_params.get('patience', finetune_cfg.patience)),
            early_stopping_min_epochs=int(finetune_cfg.early_stopping_min_epochs),
            perform_early_stopping=bool(finetune_cfg.perform_early_stopping),
            warmup_start_factor=float(finetune_cfg.warmup_start_factor),
            warmup_end_factor=float(finetune_cfg.warmup_end_factor),
            warmup_total_iters=int(finetune_cfg.warmup_total_iters),
            min_lr=float(finetune_cfg.min_lr),
        )

        val_split = 'train' if bool(trainer_cfg.get('train_only_validation', False)) else 'dev'
        dev_metrics = trainer.evaluate([domain_name], val_split, eval_batch_size, domain_for_acc=domain_name)
        test_metrics = trainer.evaluate([domain_name], 'test', eval_batch_size, domain_for_acc=domain_name)
        one_step_test_metrics = self._evaluate_one_step_test_metrics(
            model,
            domain_name,
            trial_dir,
            trial.number,
            opt_params,
        )
        if int(one_step_test_metrics.get('n_predictions', 0)) == 0:
            return float('inf')

        domain_metrics[domain_name] = {
            'dev': dev_metrics,
            'test': test_metrics,
            'test_one_step_benchmark': one_step_test_metrics,
        }

        mean_dev_loss = float(dev_metrics['loss'])
        objective_one_step_test_rmse = float(one_step_test_metrics['rmse_inter'])
        trial.set_user_attr('mean_dev_loss', mean_dev_loss)
        trial.set_user_attr('one_step_test_rmse', objective_one_step_test_rmse)
        trial.set_user_attr('one_step_test_mae', float(one_step_test_metrics.get('mae_inter', float('nan'))))
        trial.set_user_attr('one_step_test_type_acc', float(one_step_test_metrics.get('type_acc', float('nan'))))

        trial_result = {
            'trial_number': trial.number,
            'finetune_domain': domain_name,
            'optimized_params': opt_params,
            'model_params': self.fixed_model_params,
            'checkpoint_info': checkpoint_info,
            'domain_metrics': domain_metrics,
            'mean_dev_loss': mean_dev_loss,
            'objective_one_step_test_rmse': objective_one_step_test_rmse,
            'objective_note': 'Optuna objective is one-step benchmark RMSE on test split after training',
        }
        self.trial_results.append(trial_result)

        with open(os.path.join(trial_dir, 'trial_result.json'), 'w') as f:
            json.dump(trial_result, f, indent=2, default=str)

        return objective_one_step_test_rmse

    def _worker_id(self) -> str:
        return str(os.environ.get('SLURM_ARRAY_TASK_ID', os.environ.get('SLURM_PROCID', '0')))

    def save_results(self, study: optuna.Study, is_distributed: bool = False):
        if is_distributed:
            worker_id = self._worker_id()
            study_out = os.path.join(self.cfg.hp_opt_dir, f'optuna_study_worker_{worker_id}.pkl')
            trials_out = os.path.join(self.cfg.hp_opt_dir, f'all_trials_worker_{worker_id}.json')
        else:
            study_out = os.path.join(self.cfg.hp_opt_dir, 'optuna_study.pkl')
            trials_out = os.path.join(self.cfg.hp_opt_dir, 'all_trials.json')

        with open(study_out, 'wb') as f:
            pickle.dump(study, f)

        with open(trials_out, 'w') as f:
            json.dump(self.trial_results, f, indent=2, default=str)

        if is_distributed:
            unified_out = os.path.join(self.cfg.hp_opt_dir, 'all_trials.json')
            all_trials = []
            for t in study.trials:
                tr = {
                    'trial_number': t.number,
                    'params': t.params,
                    'objective_one_step_test_rmse': t.value,
                    'mean_dev_loss': t.user_attrs.get('mean_dev_loss'),
                    'one_step_test_mae': t.user_attrs.get('one_step_test_mae'),
                    'one_step_test_type_acc': t.user_attrs.get('one_step_test_type_acc'),
                    'state': str(t.state),
                }
                all_trials.append(tr)
            with open(unified_out, 'w') as f:
                json.dump(all_trials, f, indent=2, default=str)

    def optimize(self):
        OmegaConf.save(config=self.cfg, f=os.path.join(self.cfg.hp_opt_dir, 'full_config.yaml'))

        self.load_data()

        storage = self.cfg.get('optuna_storage', None)
        load_if_exists = bool(self.cfg.get('optuna_load_if_exists', True))
        is_distributed = storage is not None and str(storage).strip() != ""

        create_kwargs = {
            'direction': 'minimize',
            'study_name': self.cfg.study_name,
            'sampler': hydra.utils.instantiate(self.cfg.sampler),
            'pruner': hydra.utils.instantiate(self.cfg.pruner),
        }
        if is_distributed:
            create_kwargs['storage'] = storage
            create_kwargs['load_if_exists'] = load_if_exists

        study = optuna.create_study(**create_kwargs)

        study.optimize(self.objective, n_trials=self.cfg.n_trials, n_jobs=self.cfg.n_jobs)

        self.save_results(study, is_distributed=is_distributed)

        print(f'Number of finished trials: {len(study.trials)}')
        print(f'Best trial: #{study.best_trial.number} with objective(one-step test RMSE)={study.best_trial.value:.6f}')
        if 'mean_dev_loss' in study.best_trial.user_attrs:
            print(f"Dev loss (used for training/early stopping): {study.best_trial.user_attrs['mean_dev_loss']:.6f}")
        print('Best params:')
        for key, value in study.best_trial.params.items():
            print(f'  {key}: {value}')


@hydra.main(version_base=None, config_path='.', config_name='hp_tuning_finetune_config')
def main(cfg: DictConfig):
    optimizer = SurFFinetuneOptimizer(cfg)
    optimizer.optimize()


if __name__ == '__main__':
    main()
