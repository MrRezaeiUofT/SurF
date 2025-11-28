import torch
import numpy as np
import timesfm
import pickle
import os
import matplotlib.pyplot as plt
import time
from data import EventSequence
import json


def evaluate_forecasting_separately(context_seqs,
                        gt_seqs,
                         forecasted_seqs,
                         max_horizon: int,
                         save_dir: str = 'results_forecasting',
                         filename: str = 'surf_forecasting_evaluation_separate.json'
                        ):
    # use torch cumsum for efficiency

    total_mae_time_per_horizon = [0.0 for _ in range(max_horizon)]
    total_mse_time_per_horizon = [0.0 for _ in range(max_horizon)]
    num_sequences = 0

    for i, seq in enumerate(context_seqs):
        
        min_length = min(len(forecasted_seqs[i]), len(gt_seqs[i]), max_horizon)
        if min_length > 0:
            time_errors = torch.cumsum(torch.abs(torch.tensor(forecasted_seqs[i][:min_length]) - torch.tensor(gt_seqs[i][:min_length])), dim=0)
            mse_errors = torch.cumsum((torch.tensor(forecasted_seqs[i][:min_length]) - torch.tensor(gt_seqs[i][:min_length]))**2, dim=0)
            
            for h in range(min_length):
                total_mae_time_per_horizon[h] += time_errors[h].item()
                total_mse_time_per_horizon[h] += mse_errors[h].item()
        
        num_sequences += 1
    
    if num_sequences == 0:
        return {}
    os.makedirs(save_dir, exist_ok=True)
    analysis_path = os.path.join(save_dir, filename)
    with open(analysis_path, 'w') as f:
        json.dump({
            'mae_time_per_horizon': [total_mae_time_per_horizon[h] / (num_sequences * (h + 1)) for h in range(max_horizon)],
            'rmse_time_per_horizon': [(total_mse_time_per_horizon[h] / (num_sequences * (h + 1))) ** 0.5 for h in range(max_horizon)],
            'n_seqs': num_sequences
        }, f, indent=4)
    print(f"\nForecasting evaluation (separate horizons) saved to '{analysis_path}'")


class DataPreprocessor:
    def __init__(self, dataset_name, data_dir = './data', device = 'cpu'):
        self.dataset_name = dataset_name
        self.data_dir = data_dir
        self.device = device

    def load_dataset(self, min_len, context_size, forecast_horizon):
        """Load train, dev, and test data for a dataset"""
        print(f"Loading {self.dataset_name}...")

        # train_path = os.path.join(self.data_dir, self.dataset_name, 'train.pkl')
        # dev_path = os.path.join(self.data_dir, self.dataset_name, 'dev.pkl')
        test_path = os.path.join(self.data_dir, self.dataset_name, 'test.pkl')

        load_kwargs = {'encoding': 'latin1'} if self.dataset_name == 'retweet' else {}

        try:
            # with open(train_path, 'rb') as f:
            #     train_dict = pickle.load(f, **load_kwargs)
            # with open(dev_path, 'rb') as f:
            #     dev_dict = pickle.load(f, **load_kwargs)
            with open(test_path, 'rb') as f:
                test_dict = pickle.load(f, **load_kwargs)
            
            # Extract sequences
            # train_data = train_dict.get('train', train_dict.get('sequences', []))
            # dev_data = dev_dict.get('dev', dev_dict.get('valid', dev_dict.get('sequences', [])))
            test_data = test_dict.get('test', test_dict.get('sequences', []))

            context_seqs = []
            forecast_seqs = []
            
            for seq in test_data:
                lst = []
                if len(seq) < min_len:
                    continue
                for i, event in enumerate(seq[1:]):
                    if i < context_size + forecast_horizon:
                        lst.append(float(event['time_since_start']))
                    else:
                        break
                context_seqs.append(lst[:context_size])
                forecast_seqs.append(lst[context_size:context_size + forecast_horizon])
            
            return context_seqs, forecast_seqs
        except Exception as e:
            print(f"Error loading {self.dataset_name}: {e}")
            return None
        
def main(cfg):

    os.makedirs(cfg['save_dir'], exist_ok=True)

    torch.set_float32_matmul_precision("high")

    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    print("Loaded pretrained TimesFM model.")
    model.compile(
        timesfm.ForecastConfig(
            **cfg['forecast_cfg']
        )
    )
    print("Compiled TimesFM model for fast decoding.")

    model = model

    for dataset_name, dataset_cfg in cfg['datasets'].items():
        start = time.time()
        preprocessor = DataPreprocessor(dataset_name, cfg['data_dir'])
        infer_inputs, true_values = preprocessor.load_dataset(
            dataset_cfg['min_seq_len'],
            dataset_cfg['context_size'],
            dataset_cfg['forecast_horizon']
        )
        if infer_inputs is None or len(infer_inputs) == 0:
            continue

        print(f"\nForecasting on dataset: {dataset_name}")
        
        point_forecast, quantile_forecast = model.forecast(
            horizon=dataset_cfg['forecast_horizon'],
            inputs=infer_inputs,
        )

        evaluate_forecasting_separately(
            context_seqs=infer_inputs,
            gt_seqs=true_values,
            forecasted_seqs=point_forecast,
            max_horizon=dataset_cfg['forecast_horizon'],
            save_dir=os.path.join(cfg['save_dir'], dataset_name),
        )

        for i in range(10):
            # idx = np.random.randint(0, len(infer_inputs))
            idx = i
            original_seq = infer_inputs[idx] + true_values[idx]
            forecasted_seq = point_forecast[idx]

            plt.figure(figsize=(12, 6))
            plt.plot(range(len(original_seq)), original_seq, label='Original Sequence')
            plt.plot(range(len(infer_inputs[idx]), len(original_seq)), forecasted_seq[:len(true_values[idx])], label='Forecasted Sequence')
            plt.title(f"Dataset: {dataset_name} | Sequence Index: {idx}")
            plt.xlabel("Time Steps")
            plt.ylabel("Value")
            plt.legend()
            plt.grid()
            os.makedirs(os.path.join(cfg['save_dir'], dataset_name), exist_ok=True)
            plt.savefig(os.path.join(cfg['save_dir'], dataset_name, f'seq_{idx}_forecast.png'))


if __name__ == "__main__":

    cfg = {
        'data_dir': '/home/tejasb/projects/aip-rahulgk/tejasb/foundation_modeling/data',
        'save_dir': '/home/tejasb/projects/aip-rahulgk/tejasb/foundation_modeling/timesFM_results',
        'split': 0.5,

        'datasets': {
                'amazon':
                {   
                    'min_seq_len': 40,
                    'context_size': 30,
                    'forecast_horizon': 10,
                },
                'stackoverflow':
                {
                    'min_seq_len': 50,
                    'context_size': 30,
                    'forecast_horizon': 10,
                },
                'taxi':
                {
                    'min_seq_len': 35,
                    'context_size': 25,
                    'forecast_horizon': 10,
                },
                'earthquake':
                {
                    'min_seq_len': 15,
                    'context_size': 10,
                    'forecast_horizon': 5,
                },
                'retweet':
                {
                    'min_seq_len': 30,
                    'context_size': 20,
                    'forecast_horizon': 10,
                },
            },

        'forecast_cfg': {
            'max_context': 64,
            'max_horizon': 128,
            'normalize_inputs': False,
            'use_continuous_quantile_head': True,
            'force_flip_invariance': True,
            'infer_is_positive': True,
            'fix_quantile_crossing': True
        }
    }
    print("Starting inference...")
    main(cfg)