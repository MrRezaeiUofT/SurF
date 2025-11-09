import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.cuda import amp
import pickle
import os
import json
import time
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
import warnings
import argparse
from dataclasses import dataclass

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


class MultiDomainTPPDataLoader:
    """Multi-domain data loader"""
    
    def __init__(self, data_dir: str, device: str = 'cpu', random_seed: int = 42):
        self.data_dir = data_dir
        self.device = device
        self.random_seed = random_seed
        self.domain_data = {}
        self.num_event_types_per_domain = {}
        self.max_event_types = 0
        self.domains = {}
        self.starting_type_index_per_domain = {}
        self.max_seq_length = 0
        
    def load_domain(self, domain_name: str):
        print(f"Loading {domain_name} domain...")
        
        domain_path = os.path.join(self.data_dir, domain_name)
        train_path = os.path.join(domain_path, 'train.pkl')
        dev_path = os.path.join(domain_path, 'dev.pkl')
        test_path = os.path.join(domain_path, 'test.pkl')
        
        if not all(os.path.exists(p) for p in [train_path, dev_path, test_path]):
            print(f"Warning: {domain_name} data files not found, skipping...")
            return False
        
        load_kwargs = {'encoding': 'latin1'} if domain_name == 'retweet' else {}
        
        try:
            with open(train_path, 'rb') as f:
                train_dict = pickle.load(f, **load_kwargs)
            with open(dev_path, 'rb') as f:
                dev_dict = pickle.load(f, **load_kwargs)
            with open(test_path, 'rb') as f:
                test_dict = pickle.load(f, **load_kwargs)
            
            train_raw = train_dict['train'] if 'train' in train_dict else train_dict['sequences']
            dev_raw = dev_dict['dev'] if 'dev' in dev_dict else dev_dict.get('valid', dev_dict.get('sequences', []))
            test_raw = test_dict['test'] if 'test' in test_dict else test_dict['sequences']
            
            num_types = train_dict.get('dim_process', 
                                      dev_dict.get('dim_process', 
                                                  test_dict.get('dim_process', 10)))
            
            domain_id = len(self.domains)
            self.domains[domain_name] = domain_id
            self.starting_type_index_per_domain[domain_name] = self.max_event_types + 1

            train_seqs = [self._parse_sequence(seq, domain_name) for seq in train_raw]
            dev_seqs = [self._parse_sequence(seq, domain_name) for seq in dev_raw]
            test_seqs = [self._parse_sequence(seq, domain_name) for seq in test_raw]
            
            train_seqs = [s for s in train_seqs if s.length > 1]
            dev_seqs = [s for s in dev_seqs if s.length > 1]
            test_seqs = [s for s in test_seqs if s.length > 1]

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
            
            print(f"  {domain_name}: Train={len(train_seqs)}, Dev={len(dev_seqs)}, "
                  f"Test={len(test_seqs)}, Types={num_types}")
            
            return True
            
        except Exception as e:
            print(f"Error loading {domain_name}: {e}")
            return False
    
    def _parse_sequence(self, seq_data, domain: str):
        events = []
        max_time = 0.0
        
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
                        max_time = max(max_time, float(time_val))
                    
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
                        max_time = max(max_time, time_val)
            
            return EventSequence(events, observation_window=max_time * 1.1, domain=domain)
            
        except Exception as e:
            print(f"Error parsing sequence: {e}")
            return EventSequence([], domain=domain)
    
    def get_combined_data(self, split: str = 'train'):
        combined = []
        for domain_name in self.domain_data:
            combined.extend(self.domain_data[domain_name][split])
        return combined
    
    def get_domain_data(self, domain_name: str, split: str = 'train'):
        return self.domain_data[domain_name][split]
    
    def create_masked_batch(self, sequences: List[EventSequence], indices: List[int], device: str, mask_prob: float = 0.15):
        batch_sequences = [sequences[i] for i in indices if sequences[i].length > 1]
        
        if not batch_sequences:
            return None
        
        batch_size = len(batch_sequences)
        # max_len = max(seq.length for seq in batch_sequences) + 1 # +1 for EOS token
        max_len = self.max_seq_length + 1  # +1 for EOS token
        
        event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        inter_event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        event_types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        T_obs = torch.zeros(batch_size, device=device, dtype=torch.float32)
        domain_ids = torch.zeros(batch_size, device=device, dtype=torch.long)
        mask_positions = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        eos_mask_positions = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        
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
                mask_positions[i, 2:seq_len+1] = mask_candidates.float().to(device)
                
                eos_mask_positions[i, seq_len+1:] = 1.0

        return event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, mask_positions, eos_mask_positions

    def get_batch(self, sequences, indices, device):
        batch_sequences = [sequences[i] for i in indices if sequences[i].length > 1]
        
        if not batch_sequences:
            return None
        
        batch_size = len(batch_sequences)
        max_len = self.max_seq_length + 1
        
        event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        inter_event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        event_types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        T_obs = torch.zeros(batch_size, device=device, dtype=torch.float32)
        domain_ids = torch.zeros(batch_size, device=device, dtype=torch.long)
        eos_mask_positions = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        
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
                eos_mask_positions[i, seq_len+1:] = 1.0

        return event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, eos_mask_positions