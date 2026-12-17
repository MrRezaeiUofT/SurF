"""
SurF (Survival Foundation) — Enhanced Foundation Model for Temporal Point Processes (TPPs)

Summary of the architecture and pipeline (from the article / codebase):

  • Data: Multi-domain TPP sequences via MultiDomainTPPDataLoader; supports multiple
    domains (e.g. different event types / time scales) with optional dataset fraction.

  • Model (SurFModel):
    - Time encoding: Multi-scale sinusoidal or CTLPE-style linear for irregular continuous time.
    - Type embedding for discrete event types (+ EOS).
    - Encoder: Transformer, with an optional conformer pre-encoder (convolution-augmented) for
      local + global patterns; causal depthwise conv for local structure.
    - Intensity: Mixture-of-Exponentials (MoE) head — λ(τ) = Σ_j w_j·exp(-γ_j·τ) with closed-form
      integral; multi-scale, positive, Hawkes-like excitation/decay.
    - Outputs: type logits, mixture weights w_j, rates γ_j (no piecewise-linear intensity/slope).

  • Training loss (four components):
    - Time loss: MLE or matching (TRT-based) on the MoE intensity over inter-arrival times.
    - Type loss: cross-entropy for next-event type prediction.
    - Forecast loss: horizon prediction (e.g. when next event occurs).
    - Variance loss: (optional) regularization on predicted uncertainty.

  • Pipeline:
    1. Pre-train on all loaded domains (optional early stopping, min LR).
    2. Evaluate baseline (pre-trained only) per domain: time RMSE/MAE, SurF loss,
       type accuracy (teacher-τ) plus optional one-step benchmark (predicted Δt) and OTD.
    3. Fine-tune per domain from the pre-trained checkpoint (LR warmup, early stopping).
    4. Report improvement vs baseline and save enhanced_results.json + loss-component plots.

  • Metrics:
    - ``type_accuracy`` / ``type_accuracy_teacher_tau``: type head conditioned on **true** next τ.
    - ``one_step_benchmark``: EasyTPP-aligned RMSE + type_acc
      with **predicted** inter-arrival (Newton), comparable to ADiff4TPP next-event type accuracy.
    - ``long_horizon_otd``: optional Mei/ADiff-style sequence distance on forecast suffixes.
"""
from typing import Any, Dict, List, Optional

from .data import EventSequence, MultiDomainTPPDataLoader
from .forecast import evaluate_long_horizon_otd, evaluate_one_step_benchmark
from .model import SurFModel
from .trainer import SurFTrainer
import torch
import os
import json
import hydra
from omegaconf import DictConfig, OmegaConf
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _time_preprocessing_from_cfg(cfg) -> Optional[dict]:
    """Hydra DictConfig or plain dict → plain dict for ``MultiDomainTPPDataLoader``."""
    if cfg is None or not hasattr(cfg, "get"):
        return None
    tp = cfg.get("time_preprocessing")
    if tp is None:
        return None
    if isinstance(tp, dict):
        return tp
    if OmegaConf.is_config(tp):
        return OmegaConf.to_container(tp, resolve=True)
    return None


def _resolve_finetune_domains(cfg, loaded_domains: List[str]) -> List[str]:
    """Resolve and validate fine-tuning domains.

    Config behavior:
      - finetune_domains: null  -> fine-tune all loaded domains
      - finetune_domains: [..]  -> fine-tune only listed domains
      - finetune_domains: "x"  -> fine-tune only x
    """
    requested = cfg.get('finetune_domains', None)
    if requested is None:
        return list(loaded_domains)

    if isinstance(requested, str):
        domains = [requested]
    elif OmegaConf.is_config(requested):
        materialized = OmegaConf.to_container(requested, resolve=True)
        if isinstance(materialized, list):
            domains = [str(d) for d in materialized]
        else:
            raise TypeError(
                f"finetune_domains must be null, a string, or a list; got {type(materialized).__name__}"
            )
    elif isinstance(requested, list):
        domains = [str(d) for d in requested]
    else:
        raise TypeError(
            f"finetune_domains must be null, a string, or a list; got {type(requested).__name__}"
        )

    # Keep order while removing duplicates.
    domains = list(dict.fromkeys(domains))
    if not domains:
        raise ValueError("finetune_domains is empty; provide at least one domain or set it to null")

    missing = [d for d in domains if d not in loaded_domains]
    if missing:
        raise ValueError(
            f"finetune_domains contains domains not loaded from config.domains: {missing}. "
            f"Loaded domains: {loaded_domains}"
        )

    return domains


def _plot_loss_components(results_dir: str, hist: dict, stage: str, domain_name: str = None, forecast_loss_weight: float = None):
    """Save loss component plots (train vs dev) to results_dir. stage in ('pretrain', 'finetune').
    When forecast_loss_weight is 0, forecast loss is not plotted (not optimized, so its trend is misleading)."""
    if not hist.get('epochs'):
        return
    epochs = hist['epochs']
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    if stage == 'pretrain':
        components = [
            ('time_loss', 'Time Loss (train)', 'dev_time_loss', 'Time Loss (dev)'),
            ('type_loss', 'Type Loss (train)', 'dev_type_loss', 'Type Loss (dev)'),
            ('forecast_loss', 'Forecast Loss (train)', 'dev_time_rmse_sq', 'Forecast Loss (dev)'),
            ('variance_loss', 'Variance Loss (train)', 'dev_variance_loss', 'Variance Loss (dev)'),
            ('total_loss', 'Total Loss (train)', 'dev_total_loss', 'Total Loss (dev)'),
        ]
        for idx, (train_key, train_label, dev_key, dev_label) in enumerate(components):
            ax = axes[idx]
            if train_key == 'forecast_loss' and (forecast_loss_weight is not None and forecast_loss_weight == 0):
                ax.text(0.5, 0.5, 'Forecast Loss: disabled\n(weight=0, not optimized)', ha='center', va='center',
                       transform=ax.transAxes, fontsize=12)
                ax.set_title('Forecast Loss')
            else:
                ax.plot(epochs, hist[train_key], 'b-', label=train_label, alpha=0.8)
                ax.plot(epochs, hist[dev_key], 'r--', label=dev_label, alpha=0.8)
                ax.set_title(train_label.split(' (')[0])
                ax.legend()
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.grid(True, alpha=0.3)
        axes[5].axis('off')
    else:
        # finetune: train components only; dev has only dev_loss
        fw = forecast_loss_weight if forecast_loss_weight is not None else 1.0
        components = [
            ('time_loss', 'Time Loss'),
            ('type_loss', 'Type Loss'),
            ('forecast_loss', 'Forecast Loss'),
            ('variance_loss', 'Variance Loss'),
            ('train_loss', 'Total Train Loss'),
        ]
        for idx, (key, label) in enumerate(components):
            ax = axes[idx]
            if key == 'forecast_loss' and fw == 0:
                ax.text(0.5, 0.5, 'Forecast Loss: disabled\n(weight=0, not optimized)', ha='center', va='center',
                       transform=ax.transAxes, fontsize=12)
                ax.set_title(label)
            else:
                ax.plot(epochs, hist[key], 'b-', label=label, alpha=0.8)
                if key == 'train_loss' and hist.get('dev_loss'):
                    ax.plot(epochs, hist['dev_loss'], 'r--', label='Dev loss', alpha=0.8)
                ax.set_title(label)
                ax.legend()
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.grid(True, alpha=0.3)
        axes[5].axis('off')
    title = f'{stage.capitalize()} Loss Components'
    if domain_name:
        title += f' — {domain_name}'
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    fname = f'{stage}_loss_components.png'
    if domain_name:
        fname = f'{stage}_loss_components_{domain_name}.png'
    path = os.path.join(results_dir, fname)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")


def _bos_prepended_test_sequences(
    loader: MultiDomainTPPDataLoader, domain_name: str, split: str = "test", min_len: int = 2
) -> list:
    sequences = loader.get_domain_data(domain_name, split)
    start_idx = loader.starting_type_index_per_domain[domain_name]
    out = []
    for seq in sequences:
        if seq.length < min_len:
            continue
        bos_events = [
            {
                "idx_event": 0,
                "type_event": 0,
                "time_since_start": 0.0,
                "time_since_last_event": 0.0,
            },
        ]
        for j, ev in enumerate(seq.events):
            bos_events.append(
                {
                    "idx_event": j + 1,
                    "type_event": ev["type_event"] + start_idx,
                    "time_since_start": ev["time_since_start"],
                    "time_since_last_event": ev["time_since_last_event"],
                }
            )
        out.append(EventSequence(bos_events))
    return out


def _slim_benchmark_dict(bench: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not bench:
        return {}
    skip = {"type_confusion_matrix"}
    return {k: v for k, v in bench.items() if k not in skip}


def _run_one_step_benchmark_domain(
    config: DictConfig, loader: MultiDomainTPPDataLoader, domain_name: str, model: SurFModel, device
) -> Optional[Dict[str, Any]]:
    if not config.get("run_one_step_benchmark", True):
        return None
    start_idx = loader.starting_type_index_per_domain[domain_name]
    n_domain = loader.num_event_types_per_domain[domain_name]
    valid_type_ids = list(range(start_idx, start_idx + n_domain))
    bos_sequences = _bos_prepended_test_sequences(loader, domain_name)
    if not bos_sequences:
        return None
    fname = f"benchmark_one_step_{domain_name}.json"
    save_dir = config["results_dir"]
    bs = int(config.get("pretrain_batch_size", config.get("batch_size", 64)))
    bench = evaluate_one_step_benchmark(
        model,
        bos_sequences,
        valid_type_ids,
        device=device,
        save_dir=save_dir,
        filename=fname,
        batch_size=bs,
        epsilon=float(config.get("epsilon", 1e-4)),
        max_forecast_dt=None,
        dataset_name=domain_name,
    )
    slim = _slim_benchmark_dict(bench)
    slim["benchmark_json_path"] = os.path.join(save_dir, fname)
    return slim


def _run_long_horizon_otd_domain(
    config: DictConfig, loader: MultiDomainTPPDataLoader, domain_name: str, model: SurFModel, device
) -> Optional[Dict[str, Any]]:
    if not config.get("run_long_horizon_otd_eval", False):
        return None
    ctx_sz = config.get("long_horizon_otd_context_size")
    if ctx_sz is None:
        ctx_sz = int(config.get("finetune_forecast_context_size", 30))
    ctx_sz = int(ctx_sz)
    pred_lens_cfg = config.get("long_horizon_otd_pred_lens", [5, 10])
    pred_lens_cfg = [int(x) for x in pred_lens_cfg]
    horizon = config.get("long_horizon_otd_horizon")
    if horizon is None:
        horizon = max(pred_lens_cfg) if pred_lens_cfg else 10
    horizon = int(horizon)
    pred_lens = sorted({p for p in pred_lens_cfg if p <= horizon})
    if not pred_lens:
        return None

    start_idx = loader.starting_type_index_per_domain[domain_name]
    n_domain = loader.num_event_types_per_domain[domain_name]
    valid_type_ids = list(range(start_idx, start_idx + n_domain))
    sequences = loader.get_domain_data(domain_name, "test")
    context_seqs = []
    gt_suffixes = []
    min_need = ctx_sz + horizon
    for seq in sequences:
        if seq.length < min_need:
            continue
        ctx_events = seq.events[:ctx_sz]
        gt_events = seq.events[ctx_sz : ctx_sz + horizon]
        ctx_bos = [
            {
                "idx_event": 0,
                "type_event": 0,
                "time_since_start": 0.0,
                "time_since_last_event": 0.0,
            },
        ]
        for j, ev in enumerate(ctx_events):
            ctx_bos.append(
                {
                    "idx_event": j + 1,
                    "type_event": ev["type_event"] + start_idx,
                    "time_since_start": ev["time_since_start"],
                    "time_since_last_event": ev["time_since_last_event"],
                }
            )
        obs_end = ctx_bos[-1]["time_since_start"] if len(ctx_bos) > 1 else 0.0
        context_seqs.append(EventSequence(ctx_bos, observation_window=obs_end))
        gt_adj = []
        for j, ev in enumerate(gt_events):
            gt_adj.append(
                {
                    "idx_event": j + 1,
                    "type_event": ev["type_event"] + start_idx,
                    "time_since_start": ev["time_since_start"],
                    "time_since_last_event": ev["time_since_last_event"],
                }
            )
        gt_suffixes.append(EventSequence(gt_adj))
    if not context_seqs:
        return {"otd_error": "no_sequences_long_enough"}

    model.eval()
    pred_seqs = model.forecast_sequence(
        context_seqs,
        horizon,
        valid_type_ids=valid_type_ids,
        deterministic=True,
    )
    trans_cost = float(config.get("long_horizon_otd_trans_cost", 1.0))
    del_cost = config.get("long_horizon_otd_del_cost", [1.0])
    return evaluate_long_horizon_otd(
        gt_suffixes,
        pred_seqs,
        pred_lens,
        num_types=n_domain,
        type_offset=start_idx,
        del_cost=del_cost,
        trans_cost=trans_cost,
    )


def _attach_eval_extras(
    config: DictConfig,
    loader: MultiDomainTPPDataLoader,
    domain_name: str,
    model: SurFModel,
    device,
    metrics_dict: Dict[str, Any],
) -> None:
    bench = _run_one_step_benchmark_domain(config, loader, domain_name, model, device)
    if bench:
        metrics_dict["one_step_benchmark"] = bench
    otd = _run_long_horizon_otd_domain(config, loader, domain_name, model, device)
    if otd:
        metrics_dict["long_horizon_otd"] = otd


def run_enhanced_experiment(config: DictConfig):
    """Run enhanced foundation model experiment"""
    
    print("\n" + "="*80)
    print("ENHANCED SURF FOUNDATION MODEL EXPERIMENT")
    print("="*80)
    
    # Initialize
    loader = MultiDomainTPPDataLoader(
        config['data_dir'],
        config['device'],
        config['random_seed'],
        config.get("dataset_fraction", 1.0),
        time_preprocessing=_time_preprocessing_from_cfg(config),
        train_only_validation=bool(config.get("train_only_validation", False)),
    )
    
    # Load domains
    loaded_domains = []
    for domain_name in config['domains']:
        if loader.load_domain(domain_name):
            loaded_domains.append(domain_name)
    
    print(f"\nLoaded {len(loaded_domains)} domains: {', '.join(loaded_domains)}")
    finetune_domains = _resolve_finetune_domains(config, loaded_domains)
    print(f"Fine-tune target domains: {', '.join(finetune_domains)}")

    # add num types to the config
    with open(os.path.join(config['results_dir'], 'config.json'), 'r') as f:
        saved_config = json.load(f)
    saved_config['num_types'] = int(loader.max_event_types + 1)  # +1 for EOS token
    with open(os.path.join(config['results_dir'], 'config.json'),
                'w') as f:
            json.dump(saved_config, f, indent=2)
    
    # Initialize enhanced model (amortized intensity per intensity_variant)
    model = SurFModel(
        num_types=loader.max_event_types + 1,
        time_embedding_dim=config['time_embedding_dim'],
        type_embedding_dim=config['type_embedding_dim'],
        pred_net_hidden_dim=config['pred_net_hidden_dim'],
        transformer_ff_dim=config['transformer_ff_dim'],
        transformer_layers=config['transformer_layers'],
        transformer_heads=config['transformer_heads'],
        dropout=config['dropout'],
        epsilon=config.get('epsilon', 1e-4),
        num_mix_components=config.get('num_mix_components', 6),
        time_encoding=config.get('time_encoding', 'multiscale'),
        conv_kernel_size=config.get('conv_kernel_size', 31),
        use_conformer_pre_encoder=config.get('use_conformer_pre_encoder', False),
        conformer_pre_encoder_layers=config.get('conformer_pre_encoder_layers', 1),
        conformer_pre_encoder_scale=config.get('conformer_pre_encoder_scale', 1.0),
        type_refinement_layers=config.get('type_refinement_layers', 0),
        type_refinement_heads=config.get('type_refinement_heads', 4),
        intensity_variant=config.get('intensity_variant', 'moe'),
        num_csb_basis=config.get('num_csb_basis', 12),
        num_glq_points=config.get('num_glq_points', 8),
        num_glq_log_intensity_refs=config.get('num_glq_log_intensity_refs', 3),
    )
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Initialize trainer
    trainer = SurFTrainer(model, loader, config['device'], config)
    
    # Pre-train
    if config.get('pretrain', True):
        trainer.pretrain(config['pretrain_epochs'], config.get('pretrain_batch_size', config['batch_size']), config['pretrain_lr'], config['pretrain_patience'],
                         config['pretrain_early_stopping_min_epochs'], perform_early_stopping=config.get('pretrain_perform_early_stopping', False),
                        min_lr=config['pretrain_min_lr'])
        # Save pretrain loss component plots using the configured pretrain forecast weight.
        print("\nSaving pretrain loss component plots...")
        _plot_loss_components(
            config['results_dir'],
            trainer.training_history['pretrain'],
            'pretrain',
            forecast_loss_weight=float(config.get('pretrain_forecast_loss_weight', 0.0)),
        )
    
    # Evaluate baseline

    #################### UNCOMMENT TO ENABLE EVALUATION FINE-TUNING EXPERIMENTS ####################
    pretrain_baseline_results = {}
    pretrain_path = os.path.join(config['results_dir'], 'pretrained_foundation.pth')
    
    if os.path.exists(pretrain_path):
        model.load_state_dict(torch.load(pretrain_path, map_location=config['device']))
        
        print("\n" + "="*80)
        print("BASELINE EVALUATION (Pre-trained Only)")
        print("="*80)
        
        for domain_name in loaded_domains:
            baseline = trainer.evaluate([domain_name], 'test', config.get('pretrain_batch_size', config['batch_size']), domain_for_acc=domain_name)
            _attach_eval_extras(config, loader, domain_name, model, config['device'], baseline)
            pretrain_baseline_results[domain_name] = baseline
            line = (
                f"{domain_name:>15}: RMSE={baseline['time_rmse']:.6f}, MAE={baseline['time_mae']:.6f}, "
                f"SurF Loss={baseline['surf_loss']:.6f}, "
                f"Acc_teacher_tau={baseline['type_accuracy_teacher_tau']:.4f}"
            )
            ob = baseline.get('one_step_benchmark')
            if ob:
                line += f", bench_type_acc={ob.get('type_acc', float('nan')):.4f}, bench_rmse_inter={ob.get('rmse_inter', float('nan')):.6f}"
            print(line)
    
    # Fine-tune on each domain
    
    all_results = {}

    if config.get('finetune', False):
    
        for domain_name in finetune_domains:

            base_model = SurFModel(
                num_types=loader.max_event_types + 1,
                time_embedding_dim=config['time_embedding_dim'],
                type_embedding_dim=config['type_embedding_dim'],
                pred_net_hidden_dim=config['pred_net_hidden_dim'],
                transformer_ff_dim=config['transformer_ff_dim'],
                transformer_layers=config['transformer_layers'],
                transformer_heads=config['transformer_heads'],
                dropout=config['dropout'],
                epsilon=config.get('epsilon', 1e-4),
                num_mix_components=config.get('num_mix_components', 6),
                time_encoding=config.get('time_encoding', 'multiscale'),
                use_conformer_pre_encoder=config.get('use_conformer_pre_encoder', False),
                conformer_pre_encoder_layers=config.get('conformer_pre_encoder_layers', 1),
                conformer_pre_encoder_scale=config.get('conformer_pre_encoder_scale', 1.0),
                type_refinement_layers=config.get('type_refinement_layers', 0),
                type_refinement_heads=config.get('type_refinement_heads', 4),
                conv_kernel_size=config.get('conv_kernel_size', 31),
                intensity_variant=config.get('intensity_variant', 'moe'),
                num_csb_basis=config.get('num_csb_basis', 12),
                num_glq_points=config.get('num_glq_points', 8),
                num_glq_log_intensity_refs=config.get('num_glq_log_intensity_refs', 3),
            )
            if os.path.exists(pretrain_path):
                base_model.load_state_dict(torch.load(pretrain_path, map_location=config['device']))

            finetune_trainer = SurFTrainer(base_model, loader, config['device'], config)
            # Fine-tune
            finetune_trainer.finetune_on_domain(
                domain_name,
                config['finetune_epochs'],
                config.get('finetune_batch_size', config['batch_size']),
                config['finetune_lr'],
                config['finetune_patience'],
                config['finetune_early_stopping_min_epochs'],
                config['finetune_perform_early_stopping'],
                config['finetune_warmup_start_factor'],
                config['finetune_warmup_end_factor'],
                config['finetune_warmup_total_iters'],
                config['finetune_min_lr']
            )
            # Save finetune loss component plots for this domain
            print(f"\nSaving finetune loss component plots for {domain_name}...")
            _plot_loss_components(
                config['results_dir'],
                finetune_trainer.training_history['finetune'][domain_name],
                'finetune',
                domain_name,
                forecast_loss_weight=float(
                    getattr(
                        finetune_trainer,
                        'forecast_loss_weight',
                        config['finetune_forecast_loss_weight_per_domain'][domain_name],
                    )
                ),
            )
            
            # Load best and test
            finetuned_path = os.path.join(config['results_dir'], f'finetuned_{domain_name}.pth')
            if os.path.exists(finetuned_path):
                base_model.load_state_dict(torch.load(finetuned_path, map_location=config['device']))
            
            test_metrics = finetune_trainer.evaluate([domain_name], 'test', config.get('finetune_batch_size', config['batch_size']), domain_for_acc=domain_name)
            _attach_eval_extras(config, loader, domain_name, base_model, config['device'], test_metrics)
            
            # Calculate improvement
            if domain_name in pretrain_baseline_results:
                baseline = pretrain_baseline_results[domain_name]
                rmse_imp = ((baseline['time_rmse'] - test_metrics['time_rmse']) / baseline['time_rmse']) * 100
                mae_imp = ((baseline['time_mae'] - test_metrics['time_mae']) / baseline['time_mae']) * 100
                acc_imp = ((test_metrics['type_accuracy_teacher_tau'] - baseline['type_accuracy_teacher_tau']) / baseline['type_accuracy_teacher_tau']) * 100
                
                print(f"\n{domain_name.upper()} RESULTS:")
                print(f"  Baseline RMSE: {baseline['time_rmse']:.6f} → Fine-tuned: {test_metrics['time_rmse']:.6f} ({rmse_imp:+.2f}%)")
                print(f"  Baseline MAE:  {baseline['time_mae']:.6f} → Fine-tuned: {test_metrics['time_mae']:.6f} ({mae_imp:+.2f}%)")
                print(f"  Baseline Acc (teacher τ):  {baseline['type_accuracy_teacher_tau']:.4f} → Fine-tuned: {test_metrics['type_accuracy_teacher_tau']:.4f} ({acc_imp:+.2f}%)")
            
            all_results[domain_name] = {
                'baseline_metrics': pretrain_baseline_results.get(domain_name, {}),
                'finetune_history': finetune_trainer.training_history['finetune'][domain_name],
                'test_metrics': test_metrics
            }
    else:
        print("\n✓ Fine-tuning skipped as per configuration.")
        for domain_name in loaded_domains:
            test_metrics = trainer.evaluate([domain_name], 'test', config.get('pretrain_batch_size', config['batch_size']), domain_for_acc=domain_name)
            _attach_eval_extras(config, loader, domain_name, model, config['device'], test_metrics)
            all_results[domain_name] = {
                'baseline_metrics': pretrain_baseline_results.get(domain_name, {}),
                'finetune_history': [],
                'test_metrics': test_metrics
            }
    
    # Save results
    results_file = os.path.join(config['results_dir'], 'enhanced_results.json')
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    
    print(f"\n✓ Results saved to: {results_file}")
    
    return all_results
    #################### UNCOMMENT TO ENABLE EVALUATION FINE-TUNING EXPERIMENTS ####################

@hydra.main(config_path="../config", config_name="config")
def main(cfg):
        
    # Set seeds
    torch.manual_seed(cfg.random_seed)
    np.random.seed(cfg.random_seed)
    
    # Build config
    config = vars(cfg)
    config['do_pretrain'] = cfg.pretrain

    os.makedirs(cfg['results_dir'], exist_ok=True)

    config_dict = OmegaConf.to_container(cfg, resolve=True)
    with open(os.path.join(cfg['results_dir'], 'config.json'), 'w') as f:
        json.dump(config_dict, f, indent=2)

    # Run
    run_enhanced_experiment(cfg)
    
    print("\n✓ Enhanced foundation model experiment completed!")

if __name__ == "__main__":
    main()