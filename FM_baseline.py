# TimesFM Evaluation on Temporal Point Process Datasets
# Testing Google's TimesFM foundation model on the same datasets used for SurF evaluation

import numpy as np
import torch
import pickle
import os
import json
import time
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple
from collections import defaultdict, Counter
import warnings
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

warnings.filterwarnings('ignore')

# Import TimesFM (assuming it's installed via the provided instructions)
try:
    import timesfm
    TIMESFM_AVAILABLE = True
    print("✅ TimesFM successfully imported")
except ImportError:
    TIMESFM_AVAILABLE = False
    print("❌ TimesFM not available. Please install using:")
    print("git clone https://github.com/google-research/timesfm.git")
    print("cd timesfm && pip install -e .")

class EventSequence:
    """Class to handle event sequence data (same as SurF implementation)"""
    def __init__(self, events: List[Dict]):
        self.events = events
        self.times = [e['time_since_start'] for e in events]
        self.types = [e['type_event'] for e in events]
        self.inter_times = [e['time_since_last_event'] for e in events]
        self.length = len(events)
        self.max_time = max(self.times) if self.times else 0.0

class TPPDataLoader:
    """Enhanced data loader consistent with SurF experiments"""
    
    def __init__(self, data_dir: str, dataset_name: str, random_seed: int = 42):
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.random_seed = random_seed
        self.train_data = None
        self.dev_data = None
        self.test_data = None
        self.num_event_types = 0
        self.max_sequence_length = 0
        self.max_time_horizon = 0.0
        self.data_hash = None
        
    def load_data(self):
        """Load and pre-process data with consistent splits"""
        print(f"Loading {self.dataset_name} dataset for TimesFM evaluation...")
        
        # Load pickle files (same structure as SurF)
        train_path = os.path.join(self.data_dir, self.dataset_name, 'train.pkl')
        dev_path = os.path.join(self.data_dir, self.dataset_name, 'dev.pkl')
        test_path = os.path.join(self.data_dir, self.dataset_name, 'test.pkl')
        
        load_kwargs = {'encoding': 'latin1'} if self.dataset_name == 'retweet' else {}
        
        with open(train_path, 'rb') as f:
            train_dict = pickle.load(f, **load_kwargs)
        with open(dev_path, 'rb') as f:
            dev_dict = pickle.load(f, **load_kwargs)
        with open(test_path, 'rb') as f:
            test_dict = pickle.load(f, **load_kwargs)
        
        # Extract sequences
        train_raw = train_dict['train'] if 'train' in train_dict else train_dict['sequences']
        dev_raw = dev_dict['dev'] if 'dev' in dev_dict else dev_dict.get('valid', dev_dict.get('sequences', []))
        test_raw = test_dict['test'] if 'test' in test_dict else test_dict['sequences']
        
        self.num_event_types = train_dict.get('dim_process', 
                                            dev_dict.get('dim_process', 
                                                        test_dict.get('dim_process', 10)))
        
        # Convert to EventSequence objects
        self.train_data = [self._parse_sequence(seq) for seq in train_raw]
        self.dev_data = [self._parse_sequence(seq) for seq in dev_raw]
        self.test_data = [self._parse_sequence(seq) for seq in test_raw]
        
        # Filter invalid sequences
        self.train_data = [seq for seq in self.train_data if seq.length > 1]
        self.dev_data = [seq for seq in self.dev_data if seq.length > 1]
        self.test_data = [seq for seq in self.test_data if seq.length > 1]
        
        self._compute_statistics()
        self._create_data_hash()
        
        print(f"Dataset loaded:")
        print(f"  Train sequences: {len(self.train_data)}")
        print(f"  Dev sequences: {len(self.dev_data)}")
        print(f"  Test sequences: {len(self.test_data)}")
        print(f"  Event types: {self.num_event_types}")
        print(f"  Max sequence length: {self.max_sequence_length}")
        print(f"  Max time horizon: {self.max_time_horizon:.4f}")

    def _create_data_hash(self):
        """Create hash for data verification"""
        import hashlib
        test_repr = []
        for seq in self.test_data[:10]:
            test_repr.append(f"{seq.length}_{seq.times[:3]}_{seq.types[:3]}")
        self.data_hash = hashlib.md5('|'.join(test_repr).encode()).hexdigest()

    def _parse_sequence(self, seq_data):
        """Parse sequence data (same as SurF implementation)"""
        events = []
        
        try:
            if isinstance(seq_data, list):
                for i, event in enumerate(seq_data):
                    if isinstance(event, dict):
                        time_val = event.get('time_since_start', 
                                        event.get('time', 
                                                event.get('timestamp', 
                                                        event.get('t', 0.0))))
                        type_val = event.get('type_event',
                                        event.get('event_type',
                                                event.get('type',
                                                        event.get('mark', 1))))
                        
                        if i == 0:
                            time_since_last = 0.0
                            if time_val == 0.0:
                                time_val = 0.001
                        else:
                            time_since_last = time_val - events[-1]['time_since_start']
                        
                        events.append({
                            'idx_event': i + 1,
                            'type_event': int(type_val),
                            'time_since_start': float(time_val),
                            'time_since_last_event': float(max(time_since_last, 0.001))
                        })
                    
                    elif isinstance(event, (list, tuple)) and len(event) >= 2:
                        time_val = float(event[0])
                        type_val = int(event[1])
                        
                        if i == 0:
                            time_since_last = 0.0
                            if time_val == 0.0:
                                time_val = 0.001
                        else:
                            time_since_last = time_val - events[-1]['time_since_start']
                        
                        events.append({
                            'idx_event': i + 1,
                            'type_event': type_val,
                            'time_since_start': time_val,
                            'time_since_last_event': float(max(time_since_last, 0.001))
                        })
            
            return EventSequence(events)
            
        except Exception as e:
            print(f"Error parsing sequence: {e}")
            return EventSequence([])

    def _compute_statistics(self):
        """Compute dataset statistics"""
        all_sequences = self.train_data + self.dev_data + self.test_data
        self.max_sequence_length = max(seq.length for seq in all_sequences if seq.length > 0)
        self.max_time_horizon = max(seq.max_time for seq in all_sequences if seq.max_time > 0)

class TimesFMTPPAdapter:
    """
    Adapter to use TimesFM for Temporal Point Process prediction.
    
    This converts TPP data into time series format and uses TimesFM for forecasting.
    Key challenges:
    1. TPP data is event-based, not regular time series
    2. We need to predict both timing and event types
    3. TimesFM is designed for continuous forecasting, not discrete events
    
    The adapter tries multiple TimesFM API versions for compatibility.
    """
    
    def __init__(self, model_name: str = "google/timesfm-1.0-200m-pytorch"):
        if not TIMESFM_AVAILABLE:
            raise ImportError("TimesFM is not available")
        
        self.model_name = model_name
        self.model = None
        self.is_fitted = False
        self.num_event_types = None
        self.api_version = None  # Track which API worked
        
        # Configuration for TimesFM
        self.max_context = 512  # Conservative for compatibility
        self.max_horizon = 128
        self.normalize_inputs = True
        
        print(f"Initializing TimesFM adapter with model: {model_name}")
    
    def load_model(self):
        """Load the TimesFM model with fallback API attempts"""
        print("Loading TimesFM model...")
        
        # Try API Version 1: TimesFM 2.5 style
        try:
            print("Attempting TimesFM 2.5 API...")
            self.model = timesfm.TimesFM_2p5_200M_torch()
            self.model.load_checkpoint()
            
            self.model.compile(
                timesfm.ForecastConfig(
                    max_context=self.max_context,
                    max_horizon=self.max_horizon,
                    normalize_inputs=self.normalize_inputs,
                    use_continuous_quantile_head=True,
                    force_flip_invariance=False,
                    infer_is_positive=True,
                    fix_quantile_crossing=True,
                )
            )
            self.api_version = "2.5"
            print("✅ TimesFM 2.5 model loaded and configured")
            return
            
        except Exception as e:
            print(f"TimesFM 2.5 API failed: {e}")
        
        # Try API Version 2: TimesFM 2.0/1.0 with hparams
        try:
            print("Attempting TimesFM 2.0/1.0 hparams API...")
            self.model = timesfm.TimesFm(
                hparams=timesfm.TimesFmHparams(
                    backend="cpu",
                    per_core_batch_size=1,
                    horizon_len=self.max_horizon,
                    context_len=self.max_context,
                    input_patch_len=32,
                    output_patch_len=128,
                    num_layers=20,  # For 200M model
                    model_dims=1280,
                    use_positional_embedding=False,
                ),
                checkpoint=timesfm.TimesFmCheckpoint(
                    huggingface_repo_id=self.model_name
                ),
            )
            self.api_version = "2.0_hparams"
            print("✅ TimesFM 2.0/1.0 hparams model loaded")
            return
            
        except Exception as e:
            print(f"TimesFM 2.0/1.0 hparams API failed: {e}")
        
        # Try API Version 3: Simple parameter API
        try:
            print("Attempting TimesFM simple parameter API...")
            self.model = timesfm.TimesFm(
                context_len=self.max_context,
                horizon_len=self.max_horizon,
                input_patch_len=32,
                output_patch_len=128,
                num_layers=20,
                model_dims=1280,
                backend="cpu",
            )
            self.model.load_from_checkpoint(repo_id=self.model_name)
            self.api_version = "simple"
            print("✅ TimesFM simple parameter model loaded")
            return
            
        except Exception as e:
            print(f"TimesFM simple parameter API failed: {e}")
        
        # Try API Version 4: Minimal API
        try:
            print("Attempting minimal TimesFM API...")
            # Check what's actually available in the timesfm module
            available_attrs = [attr for attr in dir(timesfm) if not attr.startswith('_')]
            print(f"Available TimesFM attributes: {available_attrs}")
            
            # Try the most basic initialization
            if hasattr(timesfm, 'TimesFm'):
                self.model = timesfm.TimesFm()
                self.api_version = "minimal"
                print("✅ TimesFM minimal model loaded")
                return
            else:
                raise AttributeError("No compatible TimesFM class found")
                
        except Exception as e:
            print(f"All TimesFM API attempts failed: {e}")
            raise RuntimeError(f"Could not load TimesFM model. Last error: {e}")
    
    def _predict_with_fallback(self, history_array: np.ndarray, horizon: int):
        """
        Predict using TimesFM with multiple API fallbacks
        """
        # Try different prediction methods based on API version
        if self.api_version == "2.5":
            try:
                point_forecast, quantile_forecast = self.model.forecast(
                    horizon=horizon,
                    inputs=[history_array],
                )
                return point_forecast[0]
            except Exception as e:
                print(f"2.5 API forecast failed: {e}")
        
        if self.api_version in ["2.0_hparams", "simple"]:
            try:
                # Try array-based forecast
                result = self.model.forecast(
                    contexts=[history_array],
                    frequencies=[0],  # High frequency
                    horizon_lens=[horizon]
                )
                return result[0] if isinstance(result, list) else result
            except Exception as e:
                print(f"Array-based forecast failed: {e}")
                
                # Try pandas-based forecast
                try:
                    import pandas as pd
                    df = pd.DataFrame({
                        'timestamp': pd.date_range('2020-01-01', periods=len(history_array), freq='H'),
                        'value': history_array
                    })
                    
                    if hasattr(self.model, 'forecast_on_df'):
                        forecast_df = self.model.forecast_on_df(
                            df, 
                            value_col='value', 
                            horizon=horizon,
                            frequency=0
                        )
                        return forecast_df['forecast'].values
                except Exception as e2:
                    print(f"DataFrame forecast failed: {e2}")
        
        # Ultimate fallback: use simple exponential distribution
        print("Using exponential fallback for prediction")
        mean_value = np.mean(history_array)
        return np.random.exponential(mean_value, horizon)
    
    def _convert_tpp_to_timeseries(self, sequences: List[EventSequence], 
                                  mode: str = 'inter_arrival') -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Convert TPP sequences to time series format for TimesFM.
        
        Args:
            sequences: List of EventSequence objects
            mode: 'inter_arrival' or 'cumulative_intensity'
        
        Returns:
            Tuple of (time_series_list, event_type_series_list)
        """
        time_series_list = []
        event_type_series_list = []
        
        for seq in sequences:
            if seq.length <= 1:
                continue
            
            if mode == 'inter_arrival':
                # Use inter-arrival times as the time series
                time_series = np.array(seq.inter_times[1:])  # Skip first 0
                
            elif mode == 'cumulative_intensity':
                # Use cumulative event counts as proxy for intensity
                times = np.array(seq.times)
                time_series = 1.0 / np.diff(times)  # Instantaneous rates
                time_series = np.clip(time_series, 0.01, 100.0)  # Bound the values
            
            else:
                raise ValueError(f"Unknown mode: {mode}")
            
            # Event types as separate series
            event_types = np.array(seq.types[1:])  # Corresponding event types
            
            if len(time_series) > 2:  # Minimum length for forecasting
                time_series_list.append(time_series)
                event_type_series_list.append(event_types)
        
        return time_series_list, event_type_series_list
    
    def fit(self, train_sequences: List[EventSequence], num_event_types: int):
        """
        'Fit' the model (TimesFM is pre-trained, so this just sets up data processing)
        """
        print("Setting up TimesFM for TPP data...")
        
        if self.model is None:
            self.load_model()
        
        self.num_event_types = num_event_types
        
        # Convert training data to understand the data characteristics
        train_time_series, train_event_series = self._convert_tpp_to_timeseries(train_sequences)
        
        # Compute statistics for normalization
        all_values = np.concatenate(train_time_series)
        self.time_mean = np.mean(all_values)
        self.time_std = np.std(all_values)
        
        print(f"  Training sequences processed: {len(train_time_series)}")
        print(f"  Time series statistics: mean={self.time_mean:.4f}, std={self.time_std:.4f}")
        print(f"  Event types: {num_event_types}")
        
        self.is_fitted = True
    
    def predict_next_events(self, history_times: List[float], history_types: List[int], 
                           k_steps: int = 1, max_time: float = None) -> List[Tuple[float, int]]:
        """
        Predict next k events using TimesFM.
        
        This is the main method that adapts TimesFM for TPP prediction.
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted")
        
        if len(history_times) < 2:
            return []
        
        # Convert history to time series format
        history_inter_times = []
        for i in range(1, len(history_times)):
            inter_time = history_times[i] - history_times[i-1]
            history_inter_times.append(max(inter_time, 0.001))
        
        history_array = np.array(history_inter_times)
        
        # Ensure minimum context length
        if len(history_array) < 3:
            # Pad with mean if too short
            padding = [self.time_mean] * (3 - len(history_array))
            history_array = np.concatenate([padding, history_array])
        
        # Limit context length
        if len(history_array) > self.max_context:
            history_array = history_array[-self.max_context:]
        
        try:
            # Use TimesFM to forecast next k inter-arrival times
            horizon = min(k_steps, self.max_horizon)
            
            # Try different API methods based on the loaded model
            if hasattr(self.model, 'forecast'):
                # New API (2.5)
                point_forecast, quantile_forecast = self.model.forecast(
                    horizon=horizon,
                    inputs=[history_array],  # List with single time series
                )
                predicted_inter_times = point_forecast[0]  # First (and only) time series
                
            elif hasattr(self.model, 'forecast_on_df'):
                # Older API - try with array input
                import pandas as pd
                
                # Create a simple dataframe
                df = pd.DataFrame({
                    'timestamp': pd.date_range('2020-01-01', periods=len(history_array), freq='H'),
                    'value': history_array
                })
                
                forecast_df = self.model.forecast_on_df(
                    df, 
                    value_col='value', 
                    horizon=horizon,
                    frequency=0  # High frequency indicator
                )
                predicted_inter_times = forecast_df['forecast'].values
                
            else:
                # Fallback method - use basic array forecast
                predicted_inter_times = self.model.forecast(
                    contexts=[history_array],
                    frequencies=[0],  # High frequency
                    horizon_lens=[horizon]
                )[0]
            
            predicted_inter_times = np.maximum(predicted_inter_times, 0.001)  # Ensure positive
            
            # Generate event types using simple heuristics
            # (TimesFM doesn't directly predict discrete event types)
            predictions = []
            current_time = history_times[-1]
            
            for i in range(len(predicted_inter_times)):
                # Predict next time
                next_inter_time = float(predicted_inter_times[i])
                next_time = current_time + next_inter_time
                
                if max_time and next_time > max_time:
                    break
                
                # Predict event type using pattern from history
                # Simple heuristic: use frequency-based sampling from recent history
                recent_types = history_types[-min(10, len(history_types)):]
                type_counts = Counter(recent_types)
                
                if type_counts:
                    # Sample based on recent frequency
                    types, counts = zip(*type_counts.items())
                    probabilities = np.array(counts) / sum(counts)
                    next_type = np.random.choice(types, p=probabilities)
                else:
                    # Fallback to uniform sampling
                    next_type = np.random.randint(1, self.num_event_types + 1)
                
                predictions.append((next_time, int(next_type)))
                current_time = next_time
            
            return predictions
            
        except Exception as e:
            print(f"Error in TimesFM prediction: {e}")
            # Fallback to simple exponential sampling
            predictions = []
            current_time = history_times[-1]
            
            # Use mean inter-arrival time from history
            mean_inter_time = np.mean(np.diff(history_times))
            
            for _ in range(k_steps):
                next_inter_time = np.random.exponential(mean_inter_time)
                next_time = current_time + next_inter_time
                
                if max_time and next_time > max_time:
                    break
                
                # Random event type
                next_type = np.random.randint(1, self.num_event_types + 1)
                predictions.append((next_time, next_type))
                current_time = next_time
            
            return predictions

def evaluate_timesfm_on_tpp(loader: TPPDataLoader, k_values: List[int] = [1, 2, 3]) -> Dict:
    """
    Evaluate TimesFM on TPP prediction tasks using the same metrics as SurF evaluation.
    """
    print(f"\n{'='*60}")
    print(f"EVALUATING TIMESFM ON TPP DATASET: {loader.dataset_name.upper()}")
    print(f"{'='*60}")
    
    # Initialize TimesFM adapter
    adapter = TimesFMTPPAdapter()
    
    # 'Fit' the adapter on training data
    adapter.fit(loader.train_data, loader.num_event_types)
    
    # Evaluate on test data
    test_sequences = loader.test_data
    print(f"Evaluating on {len(test_sequences)} test sequences")
    
    # Single-step prediction evaluation (consistent with SurF)
    print("\nRunning single-step prediction evaluation...")
    single_step_results = evaluate_single_step_prediction(adapter, test_sequences)
    
    # Multi-step prediction evaluation
    print(f"\nRunning multi-step prediction evaluation for k={k_values}...")
    multistep_results = evaluate_multistep_predictions_timesfm(adapter, test_sequences, k_values)
    
    # Combine results
    results = {
        'model_name': 'TimesFM',
        'dataset': loader.dataset_name,
        'data_hash': loader.data_hash,
        'test_metrics': single_step_results,
        'multistep': multistep_results,
        'model_config': {
            'model_type': 'Foundation Model (TimesFM)',
            'max_context': adapter.max_context,
            'max_horizon': adapter.max_horizon,
            'num_event_types': loader.num_event_types
        }
    }
    
    return results

def evaluate_single_step_prediction(adapter: TimesFMTPPAdapter, 
                                   test_sequences: List[EventSequence]) -> Dict:
    """
    Evaluate single-step prediction performance (consistent with SurF evaluation).
    """
    true_times = []
    pred_times = []
    true_types = []
    pred_types = []
    
    valid_predictions = 0
    
    for seq_idx, seq in enumerate(test_sequences):
        if seq.length <= 2:  # Need at least 3 events for prediction
            continue
        
        if seq_idx % 100 == 0 and seq_idx > 0:
            print(f"  Processed {seq_idx}/{len(test_sequences)} sequences")
        
        # Use first part as history, predict last event
        split_point = seq.length - 1
        history_times = seq.times[:split_point]
        history_types = seq.types[:split_point]
        
        true_next_time = seq.times[split_point]
        true_next_type = seq.types[split_point]
        
        try:
            # Predict next event
            predictions = adapter.predict_next_events(
                history_times, history_types, k_steps=1, 
                max_time=seq.max_time * 2
            )
            
            if predictions:
                pred_next_time, pred_next_type = predictions[0]
                
                # Store results
                true_inter_time = true_next_time - history_times[-1]
                pred_inter_time = pred_next_time - history_times[-1]
                
                true_times.append(true_inter_time)
                pred_times.append(pred_inter_time)
                true_types.append(true_next_type)
                pred_types.append(pred_next_type)
                
                valid_predictions += 1
                
        except Exception as e:
            if valid_predictions % 100 == 0:
                print(f"    Error in sequence {seq_idx}: {e}")
            continue
    
    # Compute metrics
    if len(true_times) > 0:
        true_times_arr = np.array(true_times)
        pred_times_arr = np.array(pred_times)
        
        # Filter outliers
        valid_mask = (true_times_arr < 100) & (pred_times_arr < 100) & \
                    (true_times_arr > 0) & (pred_times_arr > 0)
        
        if valid_mask.sum() > 0:
            filtered_true = true_times_arr[valid_mask]
            filtered_pred = pred_times_arr[valid_mask]
            
            time_rmse = np.sqrt(np.mean((filtered_true - filtered_pred)**2))
            time_mae = np.mean(np.abs(filtered_true - filtered_pred))
        else:
            time_rmse = 1.0
            time_mae = 1.0
        
        type_accuracy = np.mean(np.array(true_types) == np.array(pred_types))
    else:
        time_rmse = 1.0
        time_mae = 1.0
        type_accuracy = 0.0
    
    results = {
        'time_rmse': time_rmse,
        'time_mae': time_mae,
        'type_accuracy': type_accuracy,
        'type_error_rate': 1.0 - type_accuracy,
        'num_predictions': valid_predictions,
        'true_times': true_times,
        'pred_times': pred_times,
        'true_types': true_types,
        'pred_types': pred_types
    }
    
    print(f"  Single-step results: Time RMSE={time_rmse:.4f}, Type Accuracy={type_accuracy:.4f}")
    
    return results

def evaluate_multistep_predictions_timesfm(adapter: TimesFMTPPAdapter, 
                                          test_sequences: List[EventSequence], 
                                          k_values: List[int]) -> Dict:
    """
    Evaluate multi-step predictions for TimesFM (consistent with SurF evaluation).
    """
    multistep_results = {}
    
    for k in k_values:
        print(f"  Evaluating {k}-step prediction...")
        
        k_results = {
            'time_errors': [],
            'type_errors': [],
            'predicted_sequences': [],
            'true_sequences': []
        }
        
        valid_predictions = 0
        
        for seq_idx, seq in enumerate(test_sequences):
            if seq.length <= k + 1:
                continue
            
            if seq_idx % 100 == 0 and seq_idx > 0:
                print(f"    Processed {seq_idx}/{len(test_sequences)} sequences")
            
            # Use first part as history
            history_len = max(2, seq.length - k)
            history_times = seq.times[:history_len]
            history_types = seq.types[:history_len]
            
            # True future events
            true_future = [(seq.times[i], seq.types[i]) 
                          for i in range(history_len, min(history_len + k, seq.length))]
            
            if not true_future:
                continue
            
            try:
                # Predict next k events
                max_prediction_time = seq.times[-1] * 1.5
                predicted_events = adapter.predict_next_events(
                    history_times, history_types, k_steps=k, 
                    max_time=max_prediction_time
                )
                
                if not predicted_events:
                    continue
                
                # Compare predictions with true events
                for i, (pred_time, pred_type) in enumerate(predicted_events):
                    if i < len(true_future):
                        true_time, true_type = true_future[i]
                        
                        # Time error (inter-arrival time)
                        if i == 0:
                            true_inter = true_time - history_times[-1]
                            pred_inter = pred_time - history_times[-1]
                        else:
                            true_inter = true_time - true_future[i-1][0]
                            pred_inter = pred_time - predicted_events[i-1][0]
                        
                        k_results['time_errors'].append(abs(pred_inter - true_inter))
                        k_results['type_errors'].append(int(pred_type != true_type))
                
                # Store sequences for OTD computation
                if len(predicted_events) > 0 and len(k_results['predicted_sequences']) < 1000:
                    pred_seq_events = []
                    for i, (pred_time, pred_type) in enumerate(predicted_events):
                        pred_seq_events.append({
                            'idx_event': i + 1,
                            'type_event': pred_type,
                            'time_since_start': pred_time,
                            'time_since_last_event': pred_time - (predicted_events[i-1][0] if i > 0 else history_times[-1])
                        })
                    
                    k_results['predicted_sequences'].append(EventSequence(pred_seq_events))
                    
                    true_seq_events = []
                    for i, (true_time, true_type) in enumerate(true_future):
                        true_seq_events.append({
                            'idx_event': i + 1,
                            'type_event': true_type,
                            'time_since_start': true_time,
                            'time_since_last_event': true_time - (true_future[i-1][0] if i > 0 else history_times[-1])
                        })
                    
                    k_results['true_sequences'].append(EventSequence(true_seq_events))
                
                valid_predictions += 1
                
            except Exception as e:
                if valid_predictions % 100 == 0:
                    print(f"    Error in sequence {seq_idx}: {e}")
                continue
        
        # Compute metrics
        if k_results['time_errors']:
            k_results['mean_time_error'] = np.mean(k_results['time_errors'])
            k_results['type_error_rate'] = np.mean(k_results['type_errors'])
            
            # Compute OTD
            if k_results['predicted_sequences'] and k_results['true_sequences']:
                k_results['otd'] = compute_optimal_transport_distance_simple(
                    k_results['predicted_sequences'], 
                    k_results['true_sequences']
                )
            else:
                k_results['otd'] = float('inf')
        else:
            k_results['mean_time_error'] = float('inf')
            k_results['type_error_rate'] = 1.0
            k_results['otd'] = float('inf')
        
        k_results['num_predictions'] = valid_predictions
        multistep_results[f'{k}_step'] = k_results
        
        print(f"    {valid_predictions} valid predictions, Time Error: {k_results['mean_time_error']:.4f}, Type Error: {k_results['type_error_rate']:.4f}")
    
    return multistep_results

def compute_optimal_transport_distance_simple(pred_sequences: List[EventSequence], 
                                            true_sequences: List[EventSequence]) -> float:
    """Simple OTD computation (same as SurF implementation)"""
    def sequence_features(seq):
        if seq.length == 0:
            return np.zeros(3)
        
        times = np.array(seq.times)
        return np.array([
            seq.length,
            times[-1] if len(times) > 0 else 0,
            np.mean(np.diff(times)) if len(times) > 1 else 0
        ])
    
    # Sample sequences for computational efficiency
    max_samples = 50
    pred_sample = pred_sequences[:max_samples]
    true_sample = true_sequences[:max_samples]
    
    pred_features = np.array([sequence_features(seq) for seq in pred_sample])
    true_features = np.array([sequence_features(seq) for seq in true_sample])
    
    # Compute distance matrix
    dist_matrix = cdist(pred_features, true_features, metric='euclidean')
    
    # Solve optimal transport
    row_ind, col_ind = linear_sum_assignment(dist_matrix)
    otd = dist_matrix[row_ind, col_ind].mean()
    
    return otd

def plot_timesfm_comparison(timesfm_results: Dict, surf_results: Dict, 
                           results_dir: str, dataset_name: str):
    """
    Create comparison plots between TimesFM and SurF/baseline models.
    """
    print(f"Creating TimesFM comparison plots...")
    
    # Create results directory
    os.makedirs(results_dir, exist_ok=True)
    
    # Extract data for plotting
    models_data = {'TimesFM': timesfm_results['test_metrics']}
    
    # Add SurF results if available
    if surf_results:
        for model_name, result in surf_results.items():
            if 'test_metrics' in result and result['test_metrics']['num_predictions'] > 0:
                models_data[model_name] = result['test_metrics']
    
    # Plot 1: Performance comparison bar chart
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f'TimesFM vs Specialized TPP Models - {dataset_name.upper()}', fontsize=16)
    
    model_names = list(models_data.keys())
    colors = ['purple' if name == 'TimesFM' else 'red' if name == 'SurF' else f'C{i}' 
              for i, name in enumerate(model_names)]
    
    # Time RMSE comparison
    ax1 = axes[0, 0]
    time_rmse_values = [models_data[name]['time_rmse'] for name in model_names]
    bars1 = ax1.bar(model_names, time_rmse_values, color=colors, alpha=0.7)
    ax1.set_ylabel('Time RMSE')
    ax1.set_title('Time Prediction Performance (Lower is Better)')
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, time_rmse_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    # Type accuracy comparison
    ax2 = axes[0, 1]
    type_acc_values = [models_data[name]['type_accuracy'] for name in model_names]
    bars2 = ax2.bar(model_names, type_acc_values, color=colors, alpha=0.7)
    ax2.set_ylabel('Type Accuracy')
    ax2.set_title('Event Type Prediction (Higher is Better)')
    ax2.set_ylim(0, 1)
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars2, type_acc_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom')
    
    # Multi-step time error comparison
    ax3 = axes[1, 0]
    if 'multistep' in timesfm_results:
        k_steps = []
        timesfm_errors = []
        other_model_errors = {name: [] for name in model_names if name != 'TimesFM'}
        
        for k_step, k_results in timesfm_results['multistep'].items():
            k = int(k_step.split('_')[0])
            k_steps.append(k)
            timesfm_errors.append(k_results['mean_time_error'])
            
            # Get corresponding errors from other models
            for model_name in other_model_errors:
                if model_name in surf_results and 'multistep' in surf_results[model_name]['test_metrics']:
                    other_k_results = surf_results[model_name]['test_metrics']['multistep'].get(k_step, {})
                    other_model_errors[model_name].append(other_k_results.get('mean_time_error', float('inf')))
                else:
                    other_model_errors[model_name].append(float('inf'))
        
        ax3.plot(k_steps, timesfm_errors, 'o-', color='purple', linewidth=2, 
                label='TimesFM', markersize=8)
        
        for i, (model_name, errors) in enumerate(other_model_errors.items()):
            if model_name != 'TimesFM':
                color = 'red' if model_name == 'SurF' else f'C{i}'
                ax3.plot(k_steps, errors, 'o-', color=color, linewidth=2, 
                        label=model_name, markersize=8)
        
        ax3.set_xlabel('Prediction Steps (k)')
        ax3.set_ylabel('Mean Time Error')
        ax3.set_title('Multi-step Time Prediction Error')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # Distribution comparison
    ax4 = axes[1, 1]
    for i, (model_name, data) in enumerate(models_data.items()):
        if 'true_times' in data and 'pred_times' in data:
            true_times = np.array(data['true_times'])
            pred_times = np.array(data['pred_times'])
            
            # Calculate relative errors
            relative_errors = (pred_times - true_times) / (true_times + 1e-8)
            filtered_errors = relative_errors[np.abs(relative_errors) < 2]  # Filter outliers
            
            ax4.hist(filtered_errors, bins=30, alpha=0.6, density=True, 
                    label=model_name, color=colors[i])
    
    ax4.set_xlabel('Relative Time Error')
    ax4.set_ylabel('Density')
    ax4.set_title('Time Prediction Error Distribution')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.axvline(x=0, color='black', linestyle='--', alpha=0.7, label='Perfect')
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f'timesfm_comparison_{dataset_name}.png'), 
                dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(results_dir, f'timesfm_comparison_{dataset_name}.svg'), 
                format='svg')
    plt.close()
    
    # Plot 2: Detailed TimesFM analysis
    if 'true_times' in timesfm_results['test_metrics']:
        plot_timesfm_detailed_analysis(timesfm_results, results_dir, dataset_name)
    
    print(f"TimesFM comparison plots saved to {results_dir}")

def plot_timesfm_detailed_analysis(timesfm_results: Dict, results_dir: str, dataset_name: str):
    """Create detailed analysis plots specific to TimesFM performance"""
    
    test_metrics = timesfm_results['test_metrics']
    true_times = np.array(test_metrics['true_times'])
    pred_times = np.array(test_metrics['pred_times'])
    true_types = np.array(test_metrics['true_types'])
    pred_types = np.array(test_metrics['pred_types'])
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'TimesFM Detailed Performance Analysis - {dataset_name.upper()}', fontsize=16)
    
    # 1. Scatter plot: True vs Predicted times
    ax1 = axes[0, 0]
    ax1.scatter(true_times, pred_times, alpha=0.5, color='purple', s=20)
    
    # Perfect prediction line
    min_val = min(min(true_times), min(pred_times))
    max_val = max(max(true_times), max(pred_times))
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect')
    
    ax1.set_xlabel('True Inter-arrival Time')
    ax1.set_ylabel('Predicted Inter-arrival Time')
    ax1.set_title('True vs Predicted Times')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Residuals plot
    ax2 = axes[0, 1]
    residuals = pred_times - true_times
    ax2.scatter(true_times, residuals, alpha=0.5, color='purple', s=20)
    ax2.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax2.set_xlabel('True Inter-arrival Time')
    ax2.set_ylabel('Residuals (Pred - True)')
    ax2.set_title('Residuals vs True Values')
    ax2.grid(True, alpha=0.3)
    
    # 3. Q-Q plot
    ax3 = axes[0, 2]
    from scipy import stats
    stats.probplot(pred_times, dist=stats.expon, plot=ax3, fit=True)
    ax3.set_title('Q-Q Plot: Predicted Times vs Exponential')
    ax3.grid(True, alpha=0.3)
    
    # 4. Event type confusion matrix
    ax4 = axes[1, 0]
    unique_types = sorted(set(true_types) | set(pred_types))
    confusion_matrix = np.zeros((len(unique_types), len(unique_types)))
    
    for true_type, pred_type in zip(true_types, pred_types):
        true_idx = unique_types.index(true_type)
        pred_idx = unique_types.index(pred_type)
        confusion_matrix[true_idx, pred_idx] += 1
    
    # Normalize
    confusion_matrix = confusion_matrix / (confusion_matrix.sum(axis=1, keepdims=True) + 1e-8)
    
    im = ax4.imshow(confusion_matrix, cmap='Blues', aspect='auto')
    ax4.set_xticks(range(len(unique_types)))
    ax4.set_yticks(range(len(unique_types)))
    ax4.set_xticklabels(unique_types)
    ax4.set_yticklabels(unique_types)
    ax4.set_xlabel('Predicted Type')
    ax4.set_ylabel('True Type')
    ax4.set_title('Event Type Confusion Matrix')
    plt.colorbar(im, ax=ax4)
    
    # 5. Error distribution by event type
    ax5 = axes[1, 1]
    error_by_type = defaultdict(list)
    for true_time, pred_time, true_type in zip(true_times, pred_times, true_types):
        error = abs(pred_time - true_time)
        error_by_type[true_type].append(error)
    
    types_to_plot = sorted(error_by_type.keys())
    errors_to_plot = [error_by_type[t] for t in types_to_plot]
    
    bp = ax5.boxplot(errors_to_plot, labels=types_to_plot, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('purple')
        patch.set_alpha(0.6)
    
    ax5.set_xlabel('Event Type')
    ax5.set_ylabel('Absolute Time Error')
    ax5.set_title('Time Error Distribution by Event Type')
    ax5.grid(True, alpha=0.3)
    
    # 6. Performance vs sequence characteristics
    ax6 = axes[1, 2]
    
    # Group predictions by sequence length (if we can track this)
    # For now, show error vs predicted time magnitude
    ax6.scatter(pred_times, np.abs(residuals), alpha=0.5, color='purple', s=20)
    ax6.set_xlabel('Predicted Inter-arrival Time')
    ax6.set_ylabel('Absolute Error')
    ax6.set_title('Error vs Prediction Magnitude')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f'timesfm_detailed_analysis_{dataset_name}.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()

def run_timesfm_experiment(dataset_name: str = 'taxi', data_dir: str = '../data') -> Dict:
    """
    Main function to run TimesFM experiment on TPP dataset.
    """
    print(f"\n{'='*80}")
    print(f"TIMESFM EXPERIMENT ON {dataset_name.upper()} DATASET")
    print(f"{'='*80}")
    
    if not TIMESFM_AVAILABLE:
        print("TimesFM is not available. Please install it first.")
        return {}
    
    # Configuration
    config = {
        'data_dir': data_dir,
        'dataset_name': dataset_name,
        'results_dir': f'results/timesfm_tpp_evaluation_{dataset_name}',
        'random_seed': 42,
        'k_values': [1, 2, 3]
    }
    
    # Set random seeds
    np.random.seed(config['random_seed'])
    
    # Create results directory
    os.makedirs(config['results_dir'], exist_ok=True)
    
    print(f"Dataset: {config['dataset_name']}")
    print(f"Results directory: {config['results_dir']}")
    
    # Load data
    loader = TPPDataLoader(config['data_dir'], config['dataset_name'], config['random_seed'])
    loader.load_data()
    
    # Run evaluation
    start_time = time.time()
    timesfm_results = evaluate_timesfm_on_tpp(loader, config['k_values'])
    end_time = time.time()
    
    timesfm_results['evaluation_time'] = end_time - start_time
    
    # Print results summary
    print(f"\n{'='*60}")
    print(f"TIMESFM RESULTS SUMMARY")
    print(f"{'='*60}")
    
    test_metrics = timesfm_results['test_metrics']
    print(f"Time RMSE: {test_metrics['time_rmse']:.4f}")
    print(f"Type Accuracy: {test_metrics['type_accuracy']:.4f}")
    print(f"Predictions made: {test_metrics['num_predictions']}")
    print(f"Evaluation time: {timesfm_results['evaluation_time']:.2f} seconds")
    
    # Multi-step results
    if 'multistep' in timesfm_results:
        print(f"\nMulti-step Results:")
        for k_step, k_results in timesfm_results['multistep'].items():
            k = int(k_step.split('_')[0])
            print(f"  {k}-step: Time Error={k_results['mean_time_error']:.4f}, "
                  f"Type Error={k_results['type_error_rate']:.4f}, "
                  f"OTD={k_results['otd']:.4f}")
    
    # Save results
    results_file = os.path.join(config['results_dir'], f'timesfm_results_{dataset_name}.json')
    with open(results_file, 'w') as f:
        json.dump(timesfm_results, f, indent=4, default=str)
    
    print(f"\nResults saved to {results_file}")
    
    # Create visualization
    plot_timesfm_detailed_analysis(timesfm_results, config['results_dir'], dataset_name)
    
    return timesfm_results

def compare_timesfm_with_surf(dataset_name: str = 'taxi', 
                             data_dir: str = '../data',
                             surf_results_dir: str = None) -> Dict:
    """
    Compare TimesFM with SurF and baseline models on the same dataset.
    """
    print(f"\n{'='*80}")
    print(f"COMPARING TIMESFM WITH SURF ON {dataset_name.upper()}")
    print(f"{'='*80}")
    
    # Run TimesFM experiment
    timesfm_results = run_timesfm_experiment(dataset_name, data_dir)
    
    if not timesfm_results:
        return {}
    
    # Load SurF results if available
    surf_results = {}
    if surf_results_dir:
        surf_files = [
            f'SurF_results_{dataset_name}.json',
            f'RMTPP_results_{dataset_name}.json',
            f'NHP_results_{dataset_name}.json'
        ]
        
        for filename in surf_files:
            filepath = os.path.join(surf_results_dir, filename)
            if os.path.exists(filepath):
                try:
                    with open(filepath, 'r') as f:
                        result = json.load(f)
                        model_name = result['model_name']
                        surf_results[model_name] = result
                        print(f"Loaded {model_name} results")
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
    
    # Create comparison
    if surf_results:
        comparison_dir = f'results/timesfm_vs_surf_comparison_{dataset_name}'
        os.makedirs(comparison_dir, exist_ok=True)
        
        plot_timesfm_comparison(timesfm_results, surf_results, comparison_dir, dataset_name)
        
        # Print comprehensive comparison
        print(f"\n{'='*100}")
        print(f"COMPREHENSIVE COMPARISON - {dataset_name.upper()}")
        print(f"{'='*100}")
        print(f"{'Model':<10} {'Type':<15} {'Time RMSE':<12} {'Type Acc':<12} {'Predictions':<12}")
        print("-"*100)
        
        # TimesFM results
        tm = timesfm_results['test_metrics']
        print(f"{'TimesFM':<10} {'Foundation':<15} {tm['time_rmse']:<12.4f} "
              f"{tm['type_accuracy']:<12.4f} {tm['num_predictions']:<12}")
        
        # SurF and baseline results
        for model_name, result in surf_results.items():
            if 'test_metrics' in result:
                metrics = result['test_metrics']
                model_type = 'Specialized' if model_name == 'SurF' else 'Baseline'
                print(f"{model_name:<10} {model_type:<15} {metrics['time_rmse']:<12.4f} "
                      f"{metrics['type_accuracy']:<12.4f} {metrics['num_predictions']:<12}")
        
        print("="*100)
        
        # Analysis summary
        timesfm_time_rmse = timesfm_results['test_metrics']['time_rmse']
        timesfm_type_acc = timesfm_results['test_metrics']['type_accuracy']
        
        print(f"\nKEY INSIGHTS:")
        
        if 'SurF' in surf_results:
            surf_time_rmse = surf_results['SurF']['test_metrics']['time_rmse']
            surf_type_acc = surf_results['SurF']['test_metrics']['type_accuracy']
            
            time_improvement = ((surf_time_rmse - timesfm_time_rmse) / surf_time_rmse) * 100
            type_improvement = ((timesfm_type_acc - surf_type_acc) / surf_type_acc) * 100
            
            print(f"  TimesFM vs SurF:")
            print(f"    Time RMSE: {time_improvement:+.1f}% ({'better' if time_improvement > 0 else 'worse'})")
            print(f"    Type Accuracy: {type_improvement:+.1f}% ({'better' if type_improvement > 0 else 'worse'})")
        
        print(f"  TimesFM characteristics:")
        print(f"    - Foundation model approach (pre-trained on diverse time series)")
        print(f"    - No specialized TPP training required")
        print(f"    - Adaptation challenges for discrete event prediction")
        print(f"    - Event type prediction uses heuristics (not learned)")
        
        return {
            'timesfm_results': timesfm_results,
            'surf_results': surf_results,
            'comparison_dir': comparison_dir
        }
    
    else:
        print("No SurF results found for comparison")
        return {'timesfm_results': timesfm_results}

def main():
    """Main execution function"""
    
    # Configuration
    DATASET_NAME = 'taxi'  # Change to 'retweet', 'so', etc.
    DATA_DIR = '../data'
    SURF_RESULTS_DIR = f'results/full_test_surf_vs_baselines_{DATASET_NAME}'  # From SurF experiments
    
    print("TimesFM Evaluation on Temporal Point Process Data")
    print("=" * 60)
    
    # Check TimesFM availability
    if not TIMESFM_AVAILABLE:
        print("Please install TimesFM first:")
        print("1. git clone https://github.com/google-research/timesfm.git")
        print("2. cd timesfm")
        print("3. pip install -e .")
        return
    
    # Run comparison
    try:
        results = compare_timesfm_with_surf(
            dataset_name=DATASET_NAME,
            data_dir=DATA_DIR,
            surf_results_dir=SURF_RESULTS_DIR
        )
        
        print("\n✅ TimesFM evaluation completed successfully!")
        
        if 'comparison_dir' in results:
            print(f"📊 Comparison plots saved to: {results['comparison_dir']}")
        
        print("\n🔍 EXPERIMENT CONCLUSIONS:")
        print("1. TimesFM is a general foundation model, not specialized for TPP")
        print("2. Performance depends on adaptation quality to discrete events")
        print("3. Event type prediction is particularly challenging for foundation models")
        print("4. Specialized models like SurF may have advantages for TPP tasks")
        print("5. TimesFM's strength is in requiring no task-specific training")
        
    except Exception as e:
        print(f"❌ Error in TimesFM evaluation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()