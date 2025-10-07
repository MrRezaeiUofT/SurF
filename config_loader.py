import yaml
import torch
import os
from typing import Dict, Any


def load_dataset_config(dataset_name: str, config_path: str = 'dataset_configs.yaml') -> Dict[str, Any]:
    """
    Load dataset-specific configuration from YAML file.
    
    Args:
        dataset_name: Name of the dataset (e.g., 'taxi', 'amazon', 'retweet')
        config_path: Path to the YAML configuration file
    
    Returns:
        Dictionary containing the configuration for the specified dataset
    """
    # Load YAML file
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        all_configs = yaml.safe_load(f)
    
    # Get dataset-specific config, fall back to default if not found
    if dataset_name.lower() not in all_configs:
        print(f"Warning: Configuration for '{dataset_name}' not found. Using default configuration.")
        dataset_config = all_configs.get('default', {})
    else:
        dataset_config = all_configs[dataset_name.lower()]
    
    # Add fixed parameters that don't change across datasets
    base_config = {
        'data_dir': '../data',
        'dataset_name': dataset_name.lower(),
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'random_seed': 42,
    }
    
    # Merge dataset-specific config with base config
    config = {**base_config, **dataset_config}
    
    # Add results directory
    config['results_dir'] = f'results/full_test_surf_vs_baselines_{dataset_name.lower()}'
    
    return config


def update_model_config(config: Dict[str, Any], **kwargs) -> Dict[str, Any]:
    """
    Update configuration with custom parameters.
    
    Args:
        config: Base configuration dictionary
        **kwargs: Key-value pairs to override in the configuration
    
    Returns:
        Updated configuration dictionary
    """
    updated_config = config.copy()
    updated_config.update(kwargs)
    return updated_config


def print_config(config: Dict[str, Any]):
    """Pretty print the configuration."""
    print("\n" + "="*60)
    print("EXPERIMENT CONFIGURATION")
    print("="*60)
    
    # Group parameters by category
    categories = {
        'Dataset': ['dataset_name', 'data_dir', 'results_dir'],
        'Model Architecture': ['hidden_dim', 'num_heads', 'num_layers', 'dropout'],
        'Training': ['num_epochs', 'batch_size', 'learning_rate', 'weight_decay', 'type_weight'],
        'Scheduler': ['scheduler_step', 'scheduler_gamma'],
        'Evaluation': ['eval_interval', 'print_interval', 'evaluate_multistep', 'k_values'],
        'System': ['device', 'random_seed']
    }
    
    for category, keys in categories.items():
        print(f"\n{category}:")
        for key in keys:
            if key in config:
                value = config[key]
                print(f"  {key:.<30} {value}")
    
    print("="*60 + "\n")


# Example usage functions
def get_config_for_experiment(dataset_name: str, custom_params: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Main function to get configuration for an experiment.
    
    Args:
        dataset_name: Name of the dataset
        custom_params: Optional dictionary of parameters to override
    
    Returns:
        Complete configuration dictionary
    """
    # Load base config
    config = load_dataset_config(dataset_name)
    
    # Apply custom overrides if provided
    if custom_params:
        config = update_model_config(config, **custom_params)
    
    return config


# Validation function
def validate_config(config: Dict[str, Any]) -> bool:
    """
    Validate that the configuration has all required fields.
    
    Args:
        config: Configuration dictionary to validate
    
    Returns:
        True if valid, raises ValueError otherwise
    """
    required_fields = [
        'dataset_name', 'hidden_dim', 'num_heads', 'num_layers', 
        'dropout', 'num_epochs', 'batch_size', 'learning_rate', 
        'weight_decay', 'type_weight', 'device'
    ]
    
    missing_fields = [field for field in required_fields if field not in config]
    
    if missing_fields:
        raise ValueError(f"Configuration missing required fields: {missing_fields}")
    
    # Validate value ranges
    if config['hidden_dim'] <= 0:
        raise ValueError("hidden_dim must be positive")
    if config['num_heads'] <= 0:
        raise ValueError("num_heads must be positive")
    if config['num_layers'] <= 0:
        raise ValueError("num_layers must be positive")
    if not 0 <= config['dropout'] < 1:
        raise ValueError("dropout must be in [0, 1)")
    if config['learning_rate'] <= 0:
        raise ValueError("learning_rate must be positive")
    if config['type_weight'] < 0:
        raise ValueError("type_weight must be non-negative")
    
    return True


if __name__ == "__main__":
    # Example: Load configuration for different datasets
    datasets = ['taxi', 'amazon', 'retweet', 'taobao', 'earthquake', 'stackoverflow']
    
    for dataset in datasets:
        print(f"\n{'='*60}")
        print(f"Configuration for: {dataset.upper()}")
        print('='*60)
        
        config = get_config_for_experiment(dataset)
        print_config(config)
        
        # Validate
        try:
            validate_config(config)
            print(f"✓ Configuration for {dataset} is valid")
        except ValueError as e:
            print(f"✗ Configuration error for {dataset}: {e}")
    
    # Example: Custom parameter override
    print("\n" + "="*60)
    print("Example: Custom parameter override")
    print("="*60)
    
    custom_config = get_config_for_experiment(
        'amazon',
        custom_params={
            'learning_rate': 0.0005,
            'num_epochs': 50,
            'type_weight': 0.7
        }
    )
    print_config(custom_config)