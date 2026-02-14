from wandb import config
from data import MultiDomainTPPDataLoader
from model import SurFModel
from trainer import SurFTrainer
import torch
import os
import json
import hydra
from omegaconf import DictConfig, OmegaConf
import numpy as np


def run_enhanced_experiment(config: DictConfig):
    """Run enhanced foundation model experiment"""
    
    print("\n" + "="*80)
    print("ENHANCED SURF FOUNDATION MODEL EXPERIMENT")
    print("="*80)
    
    # Initialize
    loader = MultiDomainTPPDataLoader(config['data_dir'], config['device'], config['random_seed'], config.get("dataset_fraction", 1.0))
    
    # Load domains
    loaded_domains = []
    for domain_name in config['domains']:
        if loader.load_domain(domain_name):
            loaded_domains.append(domain_name)
    
    print(f"\nLoaded {len(loaded_domains)} domains: {', '.join(loaded_domains)}")

    # add num types to the config
    with open(os.path.join(config['results_dir'], 'config.json'), 'r') as f:
        saved_config = json.load(f)
    saved_config['num_types'] = int(loader.max_event_types + 1)  # +1 for EOS token
    with open(os.path.join(config['results_dir'], 'config.json'),
                'w') as f:
            json.dump(saved_config, f, indent=2)
    
    # Initialize enhanced model (lambda as MoE when lambda_func_form: moe)
    model = SurFModel(
        num_types=loader.max_event_types + 1, # +1 for EOS token
        time_embedding_dim=config['time_embedding_dim'],
        type_embedding_dim=config['type_embedding_dim'],
        pred_net_hidden_dim=config['pred_net_hidden_dim'],
        transformer_ff_dim=config['transformer_ff_dim'],
        transformer_layers=config['transformer_layers'],
        transformer_heads=config['transformer_heads'],
        dropout=config['dropout'],
        epsilon=config.get('epsilon', 1e-4),
        num_mix_components=config.get('num_mix_components', 6),
    )
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Initialize trainer
    trainer = SurFTrainer(model, loader, config['device'], config)
    
    # Pre-train
    if config.get('pretrain', True):
        trainer.pretrain(config['pretrain_epochs'], config['batch_size'], config['pretrain_lr'], config['pretrain_patience'],
                         config['pretrain_early_stopping_min_epochs'], perform_early_stopping=config.get('pretrain_perform_early_stopping', False),
                        min_lr=config['pretrain_min_lr'])
    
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
            baseline = trainer.evaluate([domain_name], 'test', config['batch_size'])
            pretrain_baseline_results[domain_name] = baseline
            print(f"{domain_name:>15}: RMSE={baseline['time_rmse']:.6f}, MAE={baseline['time_mae']:.6f}, "
                  f"SurF Loss={baseline['surf_loss']:.6f}, Acc={baseline['type_accuracy']:.4f}")
    
    # Fine-tune on each domain
    
    all_results = {}

    if config.get('finetune', False):
    
        for domain_name in loaded_domains:

            base_model = SurFModel(
                num_types=loader.max_event_types + 1, # +1 for EOS token
                time_embedding_dim=config['time_embedding_dim'],
                type_embedding_dim=config['type_embedding_dim'],
                pred_net_hidden_dim=config['pred_net_hidden_dim'],
                transformer_ff_dim=config['transformer_ff_dim'],
                transformer_layers=config['transformer_layers'],
                transformer_heads=config['transformer_heads'],
                dropout=config['dropout'],
                epsilon=config.get('epsilon', 1e-4),
                num_mix_components=config.get('num_mix_components', 6),
            )
            if os.path.exists(pretrain_path):
                base_model.load_state_dict(torch.load(pretrain_path, map_location=config['device']))

            finetune_trainer = SurFTrainer(base_model, loader, config['device'], config)
            # Fine-tune
            finetune_trainer.finetune_on_domain(
                domain_name,
                config['finetune_epochs'],
                config['batch_size'],
                config['finetune_lr'],
                config['finetune_patience'],
                config['finetune_early_stopping_min_epochs'],
                config['finetune_perform_early_stopping'],
                config['finetune_warmup_start_factor'],
                config['finetune_warmup_end_factor'],
                config['finetune_warmup_total_iters'],
                config['finetune_min_lr']
            )
            
            # Load best and test
            finetuned_path = os.path.join(config['results_dir'], f'finetuned_{domain_name}.pth')
            if os.path.exists(finetuned_path):
                base_model.load_state_dict(torch.load(finetuned_path, map_location=config['device']))
            
            test_metrics = finetune_trainer.evaluate([domain_name], 'test', config['batch_size'])
            
            # Calculate improvement
            if domain_name in pretrain_baseline_results:
                baseline = pretrain_baseline_results[domain_name]
                rmse_imp = ((baseline['time_rmse'] - test_metrics['time_rmse']) / baseline['time_rmse']) * 100
                mae_imp = ((baseline['time_mae'] - test_metrics['time_mae']) / baseline['time_mae']) * 100
                acc_imp = ((test_metrics['type_accuracy'] - baseline['type_accuracy']) / baseline['type_accuracy']) * 100
                
                print(f"\n{domain_name.upper()} RESULTS:")
                print(f"  Baseline RMSE: {baseline['time_rmse']:.6f} → Fine-tuned: {test_metrics['time_rmse']:.6f} ({rmse_imp:+.2f}%)")
                print(f"  Baseline MAE:  {baseline['time_mae']:.6f} → Fine-tuned: {test_metrics['time_mae']:.6f} ({mae_imp:+.2f}%)")
                print(f"  Baseline Acc:  {baseline['type_accuracy']:.4f} → Fine-tuned: {test_metrics['type_accuracy']:.4f} ({acc_imp:+.2f}%)")
            
            all_results[domain_name] = {
                'baseline_metrics': pretrain_baseline_results.get(domain_name, {}),
                'finetune_history': finetune_trainer.training_history['finetune'][domain_name],
                'test_metrics': test_metrics
            }
    else:
        print("\n✓ Fine-tuning skipped as per configuration.")
        for domain_name in loaded_domains:
            test_metrics = trainer.evaluate([domain_name], 'test', config['batch_size'])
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

@hydra.main(config_path="./", config_name="config")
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