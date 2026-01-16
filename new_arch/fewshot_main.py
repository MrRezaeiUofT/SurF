from wandb import config
from fewshot_data import FewShotTPPDataLoader
from fewshot_model import FewShotSurFModel
from fewshot_trainer import FewShotSurFTrainer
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
    loader = FewShotTPPDataLoader(config['data_dir'], config['device'], config['random_seed'])
    
    # Load domains
    loaded_domains = []
    for domain in config['domains']['pretrain']:
        if domain['type'] == 'real':
            domain_name = domain['domain_name']
            if loader.load_domain(domain_name):
                loaded_domains.append(domain_name)
        elif domain['type'] == 'synthetic':
            domain_cfg = domain
            if loader.load_domain_synthetic(domain_cfg):
                loaded_domains.append(domain_cfg['domain_name'])
    
    loaded_fewshot_domains = []
    for domain in config['domains']['fewshot']:
        if domain['type'] == 'real':
            domain_name = domain['domain_name']
            if loader.load_domain_for_meta_learning(domain_name, split=domain['split']):
                loaded_fewshot_domains.append(domain_name)
        elif domain['type'] == 'synthetic':
            domain_cfg = domain
            if loader.load_synthetic_domain_for_meta_learning(domain_cfg, split=domain['split']):
                loaded_fewshot_domains.append(domain_cfg['domain_name'])
    
    print(f"\nLoaded {len(loaded_domains)} pretrain domains: {', '.join(loaded_domains)};")
    print(f"Loaded {len(loaded_fewshot_domains)} few-shot domains: {', '.join(loaded_fewshot_domains)}")

    # add num types to the config
    with open(os.path.join(config['results_dir'], 'config.json'), 'r') as f:
        saved_config = json.load(f)
    saved_config['num_types'] = int(loader.max_event_types + 1)  # +1 for EOS token
    with open(os.path.join(config['results_dir'], 'config.json'),
                'w') as f:
            json.dump(saved_config, f, indent=2)
    
    # Initialize enhanced model
    model = FewShotSurFModel(
        time_embedding_dim=config['time_embedding_dim'],
        pred_net_hidden_dim=config['pred_net_hidden_dim'],
        transformer_encoder_ff_dim=config['transformer_encoder_ff_dim'],
        transformer_encoder_layers=config['transformer_encoder_layers'],
        transformer_encoder_heads=config['transformer_encoder_heads'],
        transformer_decoder_ff_dim=config['transformer_decoder_ff_dim'],
        transformer_decoder_layers=config['transformer_decoder_layers'],
        transformer_decoder_heads=config['transformer_decoder_heads'],
        dropout=config['dropout'],
        epsilon=config.get('epsilon', 1e-4)
    )
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Initialize trainer
    trainer = FewShotSurFTrainer(model, loader, config['device'], config)
    
    # Pre-train
    if config.get('pretrain', True):
        trainer.pretrain(config['pretrain_epochs'], config['batch_size'], config['pretrain_lr'], config['pretrain_patience'],
                         config['pretrain_early_stopping_min_epochs'], perform_early_stopping=config.get('perform_early_stopping', False))
    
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
                  f"SurF Loss={baseline['surf_loss']:.6f}")

        for domain_name in loaded_fewshot_domains:
            baseline = trainer.evaluate_fewshot([domain_name], 'test', config['batch_size'])
            pretrain_baseline_results[domain_name] = baseline
            print(f"{domain_name:>15}: RMSE={baseline['fewshot_time_rmse']:.6f}, MAE={baseline['fewshot_time_mae']:.6f}, "
                  f"SurF Loss={baseline['fewshot_surf_loss']:.6f}")
    # Fine-tune on each domain
    
    all_results = {}
    for domain_name in loaded_domains:
        test_metrics = trainer.evaluate([domain_name], 'test', config['batch_size'])
        all_results[domain_name] = {
            'baseline_metrics': pretrain_baseline_results.get(domain_name, {}),
            'finetune_history': [],
            'test_metrics': test_metrics
        }
    
    for domain_name in loaded_fewshot_domains:
        test_metrics = trainer.evaluate_fewshot([domain_name], 'test', config['batch_size'])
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

@hydra.main(config_path="./", config_name="config_fewshot")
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