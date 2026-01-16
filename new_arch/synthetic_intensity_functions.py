
import torch
import numpy as np
from data import EventSequence
from omegaconf import DictConfig
from typing import List, Tuple
from collections import Counter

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
        for event_type in range(1, self.config.num_event_types + 1):
            intensity_func = self.intensity_functions[event_type - 1]
            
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
        for idx, evt in enumerate(all_events, 1):
            t = evt['time_since_start']
            events.append({
                'idx_event': idx,
                'type_event': evt['type_event'],
                'time_since_start': t,
                'time_since_last_event': t - last_time
            })
            last_time = t
        
        return EventSequence(events, observation_window=self.config.duration)

class MultiDomainDataset:
    """Manages multiple domains with different temporal patterns"""
    def __init__(self):
        self.domains = {}
        self.intensity_classes = {
            'periodic': PeriodicIntensity,
            'bursty': BurstyIntensity,
            'decay': DecayIntensity,
            'accel': AccelIntensity,
            'poisson': PoissonIntensity
        }
    
    def load_domain(self, config: DictConfig):
        print(f"\nGenerating domain: {config.domain_name} ({config.pattern_type})")
        intensity_class = self.intensity_classes[config.pattern_type]
        generator = MultiTypeSequenceGenerator(config, intensity_class)
        
        sequences = []
        for i in range(config.num_sequences):
            if i % 100 == 0:
                print(f"  {i}/{config.num_sequences}")
            seq = generator.generate_sequence()
            
            # Ensure all types present and minimum length
            types_present = set(seq.types)
            if len(types_present) == config.num_event_types and seq.length >= 5:
                sequences.append(seq)
        
        n = len(sequences)
        n_train = int(0.7 * n)
        n_val = int(0.15 * n)
        
        self.domains[config.domain_name] = {
            'config': config,
            'train': sequences[:n_train],
            'val': sequences[n_train:n_train + n_val],
            'test': sequences[n_train + n_val:],
            'generator': generator
        }
        
        print(f"  Generated: {len(sequences)} valid sequences")
        print(f"  Train: {n_train}, Val: {n_val}, Test: {len(sequences) - n_train - n_val}")
        
        # Statistics
        avg_length = np.mean([s.length for s in sequences])
        type_counts = Counter([t for s in sequences for t in s.types])
        print(f"  Avg events/seq: {avg_length:.1f}")
        print(f"  Type distribution: {dict(type_counts)}")
    
    def get_all_training_data(self) -> List[Tuple[EventSequence, str]]:
        all_data = []
        for domain_name, domain_data in self.domains.items():
            for seq in domain_data['train']:
                all_data.append((seq, domain_name))
        return all_data