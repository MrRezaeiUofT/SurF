import torch
import pickle
import os
from typing import List, Dict
import warnings
from omegaconf import DictConfig
import numpy as np
import random

warnings.filterwarnings('ignore')

class EventSequence:
    def __init__(self, events: List[Dict], observation_window: float = None, domain: str = None):
        self.events = events
        self.times = [e['time_since_start'] for e in events]
        self.types = [e['type_event'] for e in events]
        self.inter_times = [e['time_since_last_event'] for e in events]
        self.length = len(events)
        self.max_time = max(self.times) if self.times else 0.0
        self.T = observation_window if observation_window else self.max_time
        self.domain = domain

################################## Synthetic Data Classes Start ##################################

class IntensityFunction:
    """Base class for intensity functions"""
    def __init__(self, type_idx: int, config: DictConfig):
        self.type_idx = type_idx
        self.config = config
    
    def __call__(self, t):
        if isinstance(t, torch.Tensor):
            t = t.cpu().numpy()
        if np.isscalar(t):
            t = np.array([t])
        return self.compute_intensity(t)
    
    def compute_intensity(self, t):
        raise NotImplementedError

class PeriodicIntensity(IntensityFunction):
    """Sharp periodic bursts with type-specific frequencies"""
    def __init__(self, type_idx: int, config: DictConfig):
        super().__init__(type_idx, config)
        self.base_rate = 0.5
        self.peak_rate = [15.0, 18.0, 12.0][type_idx]
        self.frequency = [2.5, 3.5, 2.0][type_idx]  # Different frequencies
        self.num_peaks = int(self.frequency * config.duration / (2 * np.pi))
    
    def compute_intensity(self, t):
        rates = np.full_like(t, self.base_rate, dtype=float)
        peak_times = np.linspace(0.5, self.config.duration - 0.5, self.num_peaks)
        
        for peak_center in peak_times:
            width = 0.25
            gaussian = np.exp(-0.5 * ((t - peak_center) / width) ** 2)
            rates += (self.peak_rate - self.base_rate) * gaussian
        
        return rates

class BurstyIntensity(IntensityFunction):
    """Clustered bursts with type-specific patterns"""
    def __init__(self, type_idx: int, config: DictConfig):
        super().__init__(type_idx, config)
        self.base_rate = 0.3
        self.peak_rate = [20.0, 25.0, 22.0][type_idx]
        # Type-specific burst centers
        np.random.seed(42 + type_idx)
        self.burst_centers = np.random.uniform(1.0, config.duration - 1.0, 4)
        self.burst_width = 0.4
    
    def compute_intensity(self, t):
        rates = np.full_like(t, self.base_rate, dtype=float)
        
        for center in self.burst_centers:
            gaussian = np.exp(-0.5 * ((t - center) / self.burst_width) ** 2)
            rates += (self.peak_rate - self.base_rate) * gaussian
        
        return rates

class DecayIntensity(IntensityFunction):
    """Exponentially decaying intensity"""
    def __init__(self, type_idx: int, config: DictConfig):
        super().__init__(type_idx, config)
        self.initial_rate = [20.0, 25.0, 18.0][type_idx]
        self.final_rate = [1.0, 1.5, 2.0][type_idx]
        self.decay_rate = 2.5
    
    def compute_intensity(self, t):
        progress = t / self.config.duration
        rates = self.initial_rate * np.exp(-self.decay_rate * progress) + self.final_rate
        return rates

class AccelIntensity(IntensityFunction):
    """Accelerating intensity (quadratic growth)"""
    def __init__(self, type_idx: int, config: DictConfig):
        super().__init__(type_idx, config)
        self.initial_rate = [1.0, 1.5, 2.0][type_idx]
        self.final_rate = [20.0, 22.0, 18.0][type_idx]
    
    def compute_intensity(self, t):
        progress = t / self.config.duration
        rates = self.initial_rate + (self.final_rate - self.initial_rate) * (progress ** 2)
        return rates

class PoissonIntensity(IntensityFunction):
    """Constant homogeneous rate"""
    def __init__(self, type_idx: int, config: DictConfig):
        super().__init__(type_idx, config)
        self.rate = [8.0, 10.0, 6.0][type_idx]
    
    def compute_intensity(self, t):
        return np.full_like(t, self.rate, dtype=float)


class SparseSpikeIntensity(IntensityFunction):
    """Few, well-separated sharp spikes — low rate most of the time, rare high peaks"""
    def __init__(self, type_idx: int, config: DictConfig):
        super().__init__(type_idx, config)
        self.base_rate = 0.2
        n = getattr(config, 'num_event_types', 3)
        # 1–2 peaks per type, type-specific locations
        np.random.seed(42 + type_idx)
        num_peaks = 2
        self.peak_centers = np.sort(np.random.uniform(1.0, getattr(config, 'duration', 10.0) - 1.0, num_peaks))
        self.peak_rate = [18.0, 22.0, 15.0][type_idx % 3]
        self.peak_width = 0.15  # narrow = sparse sharp spikes

    def compute_intensity(self, t):
        rates = np.full_like(t, self.base_rate, dtype=float)
        for center in self.peak_centers:
            gaussian = np.exp(-0.5 * ((t - center) / self.peak_width) ** 2)
            rates += (self.peak_rate - self.base_rate) * gaussian
        return rates


class DenseSpikeIntensity(IntensityFunction):
    """Many frequent spikes — high rate with many peaks"""
    def __init__(self, type_idx: int, config: DictConfig):
        super().__init__(type_idx, config)
        self.base_rate = 2.0
        duration = getattr(config, 'duration', 10.0)
        # Many peaks: ~5–8 per type
        num_peaks = 5 + (type_idx % 4)
        self.peak_centers = np.linspace(0.4, duration - 0.4, num_peaks)
        self.peak_rate = [12.0, 14.0, 10.0][type_idx % 3]
        self.peak_width = 0.35  # wider overlap = dense activity

    def compute_intensity(self, t):
        rates = np.full_like(t, self.base_rate, dtype=float)
        for center in self.peak_centers:
            gaussian = np.exp(-0.5 * ((t - center) / self.peak_width) ** 2)
            rates += (self.peak_rate - self.base_rate) * gaussian
        return rates


class TypePerPeriodIntensity(IntensityFunction):
    """One type dominant per time period: type 0 in [0,T/3), type 1 in [T/3,2T/3), type 2 in [2T/3,T]"""
    def __init__(self, type_idx: int, config: DictConfig):
        super().__init__(type_idx, config)
        duration = getattr(config, 'duration', 10.0)
        n = getattr(config, 'num_event_types', 3)
        self.period_length = duration / n
        self.my_start = type_idx * self.period_length
        self.my_end = (type_idx + 1) * self.period_length
        self.peak_rate = 20.0
        self.ramp = 0.3  # smooth transition at boundaries

    def compute_intensity(self, t):
        # High in [my_start, my_end], low elsewhere with smooth ramps
        rates = np.zeros_like(t, dtype=float)
        inside = (t >= self.my_start) & (t <= self.my_end)
        before = t < self.my_start
        after = t > self.my_end
        rates[inside] = self.peak_rate
        # Ramp up
        ramp_up = (t - (self.my_start - self.ramp)) / self.ramp
        ramp_up = np.clip(ramp_up, 0, 1)
        rates[before] = self.peak_rate * ramp_up[before]
        # Ramp down
        ramp_down = (self.my_end + self.ramp - t) / self.ramp
        ramp_down = np.clip(ramp_down, 0, 1)
        rates[after] = self.peak_rate * ramp_down[after]
        return np.maximum(rates, 0.1)

class MultiTypeSequenceGenerator:
    """Generate sequences using thinning algorithm with type-specific intensities"""
    def __init__(self, config: DictConfig, intensity_class):
        self.config = config
        self.intensity_functions = [
            intensity_class(i, config) for i in range(config.num_event_types)
        ]
        # Compute max rate across all types
        time_grid = np.linspace(0, config.duration, 1000)
        max_rates = []
        for func in self.intensity_functions:
            max_rates.append(np.max(func(time_grid)))
        self.max_rate = max(max_rates) * 1.3
    
    def generate_sequence(self) -> EventSequence:
        """Generate sequence with ALL event types using thinning"""
        all_events = []
        
        # Generate events for each type independently
        for event_type in range(0, self.config.num_event_types):
            intensity_func = self.intensity_functions[event_type]
            
            t = 0.0
            type_events = []
            
            while t < self.config.duration:
                # Sample from homogeneous Poisson with max rate
                dt = np.random.exponential(1 / self.max_rate)
                t += dt
                
                if t >= self.config.duration:
                    break
                
                # Accept/reject based on intensity at this time
                current_rate = intensity_func(t)
                if np.random.random() < current_rate / self.max_rate:
                    type_events.append({
                        'type_event': event_type,
                        'time_since_start': t
                    })
            
            all_events.extend(type_events)
        
        # Sort all events by time
        all_events.sort(key=lambda x: x['time_since_start'])
        
        # Add indices and inter-arrival times
        events = []
        last_time = 0.0
        for idx, evt in enumerate(all_events):
            t = evt['time_since_start']
            events.append({
                'idx_event': idx,
                'type_event': evt['type_event'],
                'time_since_start': t,
                'time_since_last_event': t - last_time
            })
            last_time = t
        
        return EventSequence(events, observation_window=self.config.duration, domain=self.config.domain_name)
    
################################ Synthetic Data Classes End ##################################


def _normalize_time_preprocessing(tp) -> dict:
    """Resolve time_preprocessing config for MultiDomainTPPDataLoader.

    mode:
      surf_default — sort (optional), recenter, nudge, min inter floor (defaults match legacy SurF).
      adiff_aligned — list order, cumsum of pickle ``time_since_last_event`` only (matches ADiff4TPP
        ``save_dataset_as_pt`` inputs; no recenter/nudge/floor).
    """
    if not tp:
        tp = {}
    elif not isinstance(tp, dict):
        try:
            from omegaconf import OmegaConf

            if OmegaConf.is_config(tp):
                tp = OmegaConf.to_container(tp, resolve=True)
        except ImportError:
            tp = dict(tp) if tp else {}
    mode = str(tp.get('mode', 'surf_default')).lower()
    if mode == 'adiff_aligned':
        return {
            'mode': 'adiff_aligned',
            'sort_events_by_time': False,
            'recenter_to_first_event': False,
            'nudge_first_event_if_zero': False,
            'min_inter_arrival': 0.0,
            'prefer_inter_arrival_from_pickle': True,
        }
    return {
        'mode': 'surf_default',
        'sort_events_by_time': bool(tp.get('sort_events_by_time', True)),
        'recenter_to_first_event': bool(tp.get('recenter_to_first_event', True)),
        'nudge_first_event_if_zero': bool(tp.get('nudge_first_event_if_zero', True)),
        'min_inter_arrival': float(tp.get('min_inter_arrival', 1e-3)),
        'prefer_inter_arrival_from_pickle': bool(tp.get('prefer_inter_arrival_from_pickle', False)),
    }


class MultiDomainTPPDataLoader:
    """Multi-domain data loader"""
    
    def __init__(
        self,
        data_dir: str = None,
        device: str = 'cpu',
        random_seed: int = 42,
        dataset_fraction: float = 1.0,
        time_preprocessing=None,
        train_only_validation: bool = False,
    ):
        self.data_dir = data_dir
        self.device = device
        self.random_seed = random_seed
        self.domain_data = {}
        self.num_event_types_per_domain = {}
        self.max_event_types = 0
        self.domains = {}
        self.starting_type_index_per_domain = {}
        self.max_seq_length = 0
        self.dataset_fraction = dataset_fraction
        self.train_only_validation = bool(train_only_validation)

        tp = _normalize_time_preprocessing(time_preprocessing)
        self._tp_sort = tp['sort_events_by_time']
        self._tp_recenter = tp['recenter_to_first_event']
        self._tp_nudge = tp['nudge_first_event_if_zero']
        self._tp_min_inter = tp['min_inter_arrival']
        self._tp_prefer_inter = tp['prefer_inter_arrival_from_pickle']
        self._tp_mode = tp['mode']

        self.synthetic_data_domains = {
            'periodic': PeriodicIntensity,
            'bursty': BurstyIntensity,
            'decay': DecayIntensity,
            'accel': AccelIntensity,
            'poisson': PoissonIntensity,
            'sparse_spike': SparseSpikeIntensity,
            'dense_spike': DenseSpikeIntensity,
            'type_per_period': TypePerPeriodIntensity,
        }
        
    def load_domain(self, domain_name: str):
        print(f"Loading {domain_name} domain...")
        if not hasattr(self, '_tp_settings_logged'):
            print(
                f"  time_preprocessing mode={self._tp_mode} "
                f"(sort={self._tp_sort}, recenter={self._tp_recenter}, "
                f"nudge_zero={self._tp_nudge}, min_inter={self._tp_min_inter}, "
                f"prefer_pickle_inter={self._tp_prefer_inter})"
            )
            self._tp_settings_logged = True

        domain_path = os.path.join(self.data_dir, domain_name)
        train_path = os.path.join(domain_path, 'train.pkl')
        dev_path = os.path.join(domain_path, 'dev.pkl')
        test_path = os.path.join(domain_path, 'test.pkl')

        required_paths = [train_path, test_path]
        if not self.train_only_validation:
            required_paths.append(dev_path)
        if not all(os.path.exists(p) for p in required_paths):
            print(f"Warning: {domain_name} data files not found, skipping...")
            return False
        
        load_kwargs = {'encoding': 'latin1'} if domain_name == 'retweet' else {}
        
        try:
            with open(train_path, 'rb') as f:
                train_dict = pickle.load(f, **load_kwargs)
            if self.train_only_validation:
                dev_dict = {}
                dev_raw = []
            else:
                with open(dev_path, 'rb') as f:
                    dev_dict = pickle.load(f, **load_kwargs)
                dev_raw = dev_dict['dev'] if 'dev' in dev_dict else dev_dict.get('valid', dev_dict.get('sequences', []))
            with open(test_path, 'rb') as f:
                test_dict = pickle.load(f, **load_kwargs)
            
            train_raw = train_dict['train'] if 'train' in train_dict else train_dict['sequences']
            test_raw = test_dict['test'] if 'test' in test_dict else test_dict['sequences']
            
            num_types = train_dict.get(
                'dim_process',
                dev_dict.get('dim_process', test_dict.get('dim_process', 10)) if dev_dict else test_dict.get('dim_process', 10),
            )
            
            domain_id = len(self.domains)
            self.domains[domain_name] = domain_id
            self.starting_type_index_per_domain[domain_name] = self.max_event_types + 1

            train_seqs = [self._parse_sequence(seq, domain_name) for seq in train_raw]
            dev_seqs = [self._parse_sequence(seq, domain_name) for seq in dev_raw]
            test_seqs = [self._parse_sequence(seq, domain_name) for seq in test_raw]
            
            train_seqs = [s for s in train_seqs if s.length > 1]
            dev_seqs = [s for s in dev_seqs if s.length > 1]
            test_seqs = [s for s in test_seqs if s.length > 1]

            train_indices = random.sample(range(0, len(train_seqs)), int(len(train_seqs) * self.dataset_fraction))
            # dev_indices = random.sample(range(0, len(dev_seqs)), int(len(dev_seqs) * self.dataset_fraction))
            # test_indices = random.sample(range(0, len(test_seqs)), int(len(test_seqs) * self.dataset_fraction))

            train_seqs = [train_seqs[i] for i in train_indices]
            # dev_seqs = [dev_seqs[i] for i in dev_indices]
            # test_seqs = [test_seqs[i] for i in test_indices]

            self.max_seq_length = max(self.max_seq_length, 
                                      max((s.length for s in train_seqs), default=0),
                                      max((s.length for s in dev_seqs), default=0),
                                      max((s.length for s in test_seqs), default=0))
            
            self.domain_data[domain_name] = {
                'train': train_seqs,
                'dev': dev_seqs,
                'test': test_seqs
            }
            
            self.num_event_types_per_domain[domain_name] = num_types
            self.max_event_types += num_types
            
            dev_note = " (train-only validation)" if self.train_only_validation else ""
            print(f"  {domain_name}: Train={len(train_seqs)}, Dev={len(dev_seqs)}{dev_note}, "
                  f"Test={len(test_seqs)}, Types={num_types}")
            
            return True
            
        except Exception as e:
            print(f"Error loading {domain_name}: {e}")
            return False
        
    def load_domain_synthetic(self, domain_cfg: DictConfig):
        # Support pattern_type from synthetic_patterns.py (hawkes_cascade, periodic_seasons, etc.)
        pattern_type = getattr(domain_cfg, 'pattern_type', None)
        if pattern_type is not None:
            try:
                from synthetic_patterns import generate_synthetic_sequences, PATTERN_GENERATORS
            except ImportError:
                pass
            else:
                if pattern_type in PATTERN_GENERATORS:
                    return self._load_domain_synthetic_patterns(domain_cfg, pattern_type)

        if domain_cfg.domain_name not in self.synthetic_data_domains:
            print(f"Synthetic domain {domain_cfg.domain_name} not recognized.")
            return False

        intensity_class = self.synthetic_data_domains[domain_cfg.domain_name]
        generator = MultiTypeSequenceGenerator(domain_cfg, intensity_class)
        sequences = []
        for i in range(domain_cfg.num_sequences):
            if i % 100 == 0:
                print(f"  {i}/{domain_cfg.num_sequences}")
            seq = generator.generate_sequence()

            # Ensure all types present and minimum length
            types_present = set(seq.types)
            if len(types_present) == domain_cfg.num_event_types and seq.length >= 5:
                sequences.append(seq)

        n = len(sequences)
        n_train = int(0.7 * n)
        n_val = int(0.15 * n)

        self.domain_data[domain_cfg.domain_name] = {
            'config': domain_cfg,
            'train': sequences[:n_train],
            'dev': sequences[n_train:n_train + n_val],
            'test': sequences[n_train + n_val:],
            'generator': generator
        }

        self.max_seq_length = max(self.max_seq_length,
                            max((s.length for s in self.domain_data[domain_cfg.domain_name]['train']), default=0),
                            max((s.length for s in self.domain_data[domain_cfg.domain_name]['dev']), default=0),
                            max((s.length for s in self.domain_data[domain_cfg.domain_name]['test']), default=0))

        domain_id = len(self.domains)
        self.domains[domain_cfg.domain_name] = domain_id
        self.starting_type_index_per_domain[domain_cfg.domain_name] = self.max_event_types + 1
        self.num_event_types_per_domain[domain_cfg.domain_name] = domain_cfg.num_event_types
        self.max_event_types += domain_cfg.num_event_types

        return True

    def _load_domain_synthetic_patterns(self, domain_cfg: DictConfig, pattern_type: str):
        """Load synthetic data using synthetic_patterns.PATTERN_GENERATORS (returns list of (times, types))."""
        from synthetic_patterns import generate_synthetic_sequences

        num_sequences = getattr(domain_cfg, 'num_sequences', 200)
        num_event_types = getattr(domain_cfg, 'num_event_types', 3)
        duration = getattr(domain_cfg, 'duration', 12.0)

        raw_list = generate_synthetic_sequences(
            pattern_type,
            num_sequences=num_sequences,
            num_event_types=num_event_types,
            duration=duration,
        )
        domain_name = getattr(domain_cfg, 'domain_name', pattern_type)

        sequences = []
        for times, types in raw_list:
            if len(times) < 5:
                continue
            events = []
            last_t = 0.0
            for idx, (t, k) in enumerate(zip(times, types)):
                events.append({
                    'idx_event': idx,
                    'type_event': int(k),
                    'time_since_start': float(t),
                    'time_since_last_event': t - last_t,
                })
                last_t = t
            seq = EventSequence(events, observation_window=duration, domain=domain_name)
            sequences.append(seq)

        n = len(sequences)
        if n == 0:
            print(f"No valid sequences for {domain_name} ({pattern_type}).")
            return False
        n_train = int(0.7 * n)
        n_val = int(0.15 * n)

        self.domain_data[domain_name] = {
            'config': domain_cfg,
            'train': sequences[:n_train],
            'dev': sequences[n_train:n_train + n_val],
            'test': sequences[n_train + n_val:],
        }
        print(f"  {domain_name}: Train={len(sequences[:n_train])}, Dev={len(sequences[n_train:n_train + n_val])}, "
              f"Test={len(sequences[n_train + n_val:])}, Types={num_event_types}")
        self.max_seq_length = max(
            self.max_seq_length,
            max((s.length for s in self.domain_data[domain_name]['train']), default=0),
            max((s.length for s in self.domain_data[domain_name]['dev']), default=0),
            max((s.length for s in self.domain_data[domain_name]['test']), default=0),
        )
        domain_id = len(self.domains)
        self.domains[domain_name] = domain_id
        self.starting_type_index_per_domain[domain_name] = self.max_event_types + 1
        self.num_event_types_per_domain[domain_name] = num_event_types
        self.max_event_types += num_event_types
        return True

    
    def _parse_sequence_from_pickle_inter_arrivals(self, seq_data: list, domain: str):
        """Use per-event ``time_since_last_event`` in list order; cumsum → ``time_since_start``."""
        inters = []
        types = []
        for event in seq_data:
            if not isinstance(event, dict) or 'time_since_last_event' not in event:
                return None
            inters.append(float(event['time_since_last_event']))
            type_val = event.get(
                'type_event',
                event.get('event_type', event.get('type', event.get('mark', 1))),
            )
            types.append(int(type_val))
        if not inters:
            return None
        m = self._tp_min_inter
        events = []
        acc = 0.0
        for j, raw_dt in enumerate(inters):
            dt = float(max(raw_dt, m) if m > 0 else raw_dt)
            acc += dt
            events.append(
                {
                    'idx_event': j + 1,
                    'type_event': types[j],
                    'time_since_start': float(acc),
                    'time_since_last_event': dt,
                }
            )
        max_time = events[-1]['time_since_start']
        return EventSequence(events, observation_window=max_time * 1.1, domain=domain)

    def _parse_sequence_cumulative_path(self, seq_data, domain: str):
        """Build from cumulative-time fields; optional sort / recenter / nudge / inter floor."""
        events = []
        if isinstance(seq_data, list):
            for i, event in enumerate(seq_data):
                if isinstance(event, dict):
                    time_val = event.get(
                        'time_since_start',
                        event.get('time', event.get('timestamp', event.get('t', 0.0))),
                    )
                    type_val = event.get(
                        'type_event',
                        event.get('event_type', event.get('type', event.get('mark', 1))),
                    )
                    events.append(
                        {
                            'idx_event': i + 1,
                            'type_event': int(type_val),
                            'time_since_start': float(time_val),
                        }
                    )

                elif isinstance(event, (list, tuple)) and len(event) >= 2:
                    time_val = float(event[0])
                    type_val = int(event[1])
                    events.append(
                        {
                            'idx_event': i + 1,
                            'type_event': type_val,
                            'time_since_start': time_val,
                        }
                    )

        if not events:
            return EventSequence([], domain=domain)

        if self._tp_sort:
            events.sort(key=lambda e: e['time_since_start'])

        if self._tp_recenter:
            t0 = events[0]['time_since_start']
            for ev in events:
                ev['time_since_start'] -= t0

        if self._tp_nudge and events[0]['time_since_start'] == 0.0:
            events[0]['time_since_start'] = 0.001
        events[0]['time_since_last_event'] = events[0]['time_since_start']

        m = self._tp_min_inter
        for j in range(1, len(events)):
            dt = events[j]['time_since_start'] - events[j - 1]['time_since_start']
            if m > 0:
                events[j]['time_since_last_event'] = float(max(dt, m))
            else:
                events[j]['time_since_last_event'] = float(dt)

        for j, ev in enumerate(events):
            ev['idx_event'] = j + 1

        max_time = events[-1]['time_since_start']
        return EventSequence(events, observation_window=max_time * 1.1, domain=domain)

    def _parse_sequence(self, seq_data, domain: str):
        try:
            if isinstance(seq_data, list) and self._tp_prefer_inter:
                parsed = self._parse_sequence_from_pickle_inter_arrivals(seq_data, domain)
                if parsed is not None:
                    return parsed
            return self._parse_sequence_cumulative_path(seq_data, domain)
        except Exception as e:
            print(f"Error parsing sequence: {e}")
            return EventSequence([], domain=domain)


    def get_combined_data(self, split: str = 'train', return_domain_wise: bool = False):
        combined = []
        if return_domain_wise:
            domain_wise = {}
        for domain_name in self.domain_data:
            combined.extend(self.domain_data[domain_name][split])
            if return_domain_wise:
                domain_wise[domain_name] = self.domain_data[domain_name][split]
        if return_domain_wise:
            return combined, domain_wise
        else:
            return combined

    def get_balanced_combined_data(self, split: str = 'train', target_per_domain: int = None):
        """Return a combined list with equal representation from each domain.

        Every domain is upsampled (with replacement) to match the largest
        domain so no data is discarded.  Domains that already have
        ``target_per_domain`` sequences are included in full (shuffled).
        """
        domain_seqs = {d: self.domain_data[d][split] for d in self.domain_data}
        sizes = [len(s) for s in domain_seqs.values()]
        if target_per_domain is None:
            target_per_domain = max(sizes)

        combined = []
        for seqs in domain_seqs.values():
            n = len(seqs)
            if n >= target_per_domain:
                indices = np.random.permutation(n)[:target_per_domain]
            else:
                indices = np.random.choice(n, target_per_domain, replace=True)
            combined.extend(seqs[i] for i in indices)
        return combined

    def get_domain_data(self, domain_name: str, split: str = 'train'):
        return self.domain_data[domain_name][split]

    def get_type_counts(self, num_types: int, domain_name: str = None) -> torch.Tensor:
        """Count event type occurrences in the training set (for class-balanced loss).
        Returns (num_types,) long tensor. Uses global type indices.

        Args:
            num_types: size of the global type vocabulary.
            domain_name: if provided, count only events from this domain's
                         training split (used during finetuning for
                         domain-specific class weights).
        """
        if domain_name is not None:
            train_data = self.get_domain_data(domain_name, 'train')
        else:
            train_data = self.get_combined_data('train')
        counts = torch.zeros(num_types, dtype=torch.long)
        for seq in train_data:
            offset = self.starting_type_index_per_domain.get(seq.domain, 1)
            for t in seq.types:
                global_t = int(t) + offset
                if 0 <= global_t < num_types:
                    counts[global_t] += 1
        return counts

    def create_masked_batch(self, sequences: List[EventSequence], indices: List[int], device: str, mask_prob: float = 0.15):
        batch_sequences = [sequences[i] for i in indices if sequences[i].length > 1]
        
        if not batch_sequences:
            return None
        
        batch_size = len(batch_sequences)
        # Pad to the longest sequence in THIS batch (+1 for BOS slot).
        # Using the global max_seq_length is correct but wastes O(10×) memory/compute
        # when short-sequence domains (taxi, earthquake) share a batch with long ones
        # (stackoverflow, taobao). Attention cost is O(L²), so this matters greatly.
        max_len = max(seq.length for seq in batch_sequences) + 1
        
        event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        inter_event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        event_types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        T_obs = torch.zeros(batch_size, device=device, dtype=torch.float32)
        domain_ids = torch.zeros(batch_size, device=device, dtype=torch.long)
        mask_positions = torch.zeros(batch_size, max_len, device=device, dtype=torch.bool)
        eos_mask_positions = torch.zeros(batch_size, max_len, device=device, dtype=torch.bool)
        
        for i, seq in enumerate(batch_sequences):
            seq_len = seq.length
            lengths[i] = seq_len
            T_obs[i] = seq.T
            domain_ids[i] = self.domains[seq.domain]
            
            times_tensor = torch.tensor(seq.times, dtype=torch.float32)
            types_tensor = torch.tensor(seq.types, dtype=torch.long)

            event_times[i, 1:seq_len + 1] = times_tensor.to(device)
            inter_event_times[i, 1:seq_len + 1] = torch.tensor(seq.inter_times, dtype=torch.float32).to(device)
            event_types[i, 1:seq_len + 1] = types_tensor.to(device) + self.starting_type_index_per_domain[seq.domain]
            # event_types[i, seq_len + 1:] = -1
            
            # Mask events (not first)
            if seq_len > 1:
                mask_candidates = torch.rand(seq_len - 1) < mask_prob
                mask_positions[i, 2:seq_len+1] = mask_candidates.to(device)
                
                eos_mask_positions[i, seq_len+1:] = True

        return event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, mask_positions, eos_mask_positions

    def get_batch(self, sequences, indices, device):
        batch_sequences = [sequences[i] for i in indices if sequences[i].length > 1]
        
        if not batch_sequences:
            return None
        
        batch_size = len(batch_sequences)
        # Use per-batch max length (same reasoning as create_masked_batch above).
        max_len = max(seq.length for seq in batch_sequences) + 1
        
        event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        inter_event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        event_types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        T_obs = torch.zeros(batch_size, device=device, dtype=torch.float32)
        domain_ids = torch.zeros(batch_size, device=device, dtype=torch.long)
        eos_mask_positions = torch.zeros(batch_size, max_len, device=device, dtype=torch.bool)
        
        for i, seq in enumerate(batch_sequences):
            seq_len = seq.length
            lengths[i] = seq_len
            T_obs[i] = seq.T
            domain_ids[i] = self.domains[seq.domain]
            
            times_tensor = torch.tensor(seq.times, dtype=torch.float32)
            types_tensor = torch.tensor(seq.types, dtype=torch.long)
            
            event_times[i, 1:seq_len + 1] = times_tensor.to(device)
            inter_event_times[i, 1:seq_len + 1] = torch.tensor(seq.inter_times, dtype=torch.float32).to(device)
            event_types[i, 1:seq_len + 1] = types_tensor.to(device) + self.starting_type_index_per_domain[seq.domain]

            if seq_len > 1:
                eos_mask_positions[i, seq_len+1:] = True

        return event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, eos_mask_positions