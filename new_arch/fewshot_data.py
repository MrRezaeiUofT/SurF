from data import MultiDomainTPPDataLoader, EventSequence
import torch
from omegaconf import DictConfig
from typing import Dict, List, Optional

class FewShotTPPDataLoader(MultiDomainTPPDataLoader):
    def __init__(self, data_dir: str = None, device: str = 'cpu', random_seed: int = 42):
        super().__init__(data_dir=data_dir, device=device, random_seed=random_seed)

    def load_domain_for_meta_learning(self, domain_name: str, split: str):
        if split not in ['train', 'dev', 'test']:
            raise ValueError(f"Invalid split name: {split}. Must be one of ['train', 'dev', 'test']")
        
        super().load_domain(domain_name)
        self.domain_data[domain_name]['type'] = f'meta_{split}'
        return True
    
    def load_synthetic_domain_for_meta_learning(self, config: DictConfig, split: str):
        if split not in ['train', 'dev', 'test']:
            raise ValueError(f"Invalid split name: {split}. Must be one of ['train', 'dev', 'test']")
        
        super().load_domain_synthetic(config)
        domain_name = config['domain_name']
        self.domain_data[domain_name]['type'] = f'meta_{split}'
        return True

    def load_domain(self, domain_name):
        ret = super().load_domain(domain_name)
        if ret:
            self.domain_data[domain_name]['type'] = 'pretrain'
        return ret
    
    def load_domain_synthetic(self, domain_cfg):
        ret = super().load_domain_synthetic(domain_cfg)
        if ret:
            domain_name = domain_cfg['domain_name']
            self.domain_data[domain_name]['type'] = 'pretrain'
        return ret
    
    def get_combined_data_fewshot(self, split: str, return_domain_wise: bool = False, domains:Optional[List[str]] = None):
        combined = []
        if return_domain_wise:
            domain_wise = {}
        if domains is not None:
            domains = set(domains).intersection(set(self.domain_data.keys()))
        else:
            domains = self.domain_data.keys()
        for domain_name in domains:
            if self.domain_data[domain_name]['type'] != f'meta_{split}':
                continue
            combined.extend(self.domain_data[domain_name][split])
            if return_domain_wise:
                domain_wise[domain_name] = self.domain_data[domain_name][split]
        if return_domain_wise:
            return combined, domain_wise
        else:
            return combined

    def create_masked_fewshot_batch(self, sequences: List[EventSequence], domain_wise_sequences: Dict[str, List[EventSequence]],
                                     indices: List[int], device: str, mask_prob: float = 0.15, batch_size: int = 32):
         
        query_sequences = [sequences[i] for i in indices[:batch_size]]
        support_size = torch.randint(3, 10, (1,)).item()
        
        # Group queries by domain
        domain_to_queries = {}
        for idx, query_seq in enumerate(query_sequences):
            domain = query_seq.domain
            if domain not in domain_to_queries:
                domain_to_queries[domain] = []
            domain_to_queries[domain].append((idx, query_seq))

        # Vectorized sampling per domain
        batch_support_sets = [None] * len(query_sequences)
        
        for domain, queries in domain_to_queries.items():
            domain_seqs = domain_wise_sequences[domain]
            n_seqs = len(domain_seqs)
            n_queries = len(queries)
            
            # Sample ALL support indices at once: shape (n_queries, support_size)
            support_indices = torch.randint(0, n_seqs, (n_queries, support_size))
            
            # Assign support sets to corresponding positions
            for i, (original_idx, query_seq) in enumerate(queries):
                support_set = [domain_seqs[idx] for idx in support_indices[i]]
                batch_support_sets[original_idx] = support_set
        
        max_len = self.max_seq_length + 1  # +1 for EOS token

        # for query sequences

        query_event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        query_inter_event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        query_lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        query_T_obs = torch.zeros(batch_size, device=device, dtype=torch.float32)
        query_domain_ids = torch.zeros(batch_size, device=device, dtype=torch.long)
        query_decoder_mask_positions = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        query_decoder_eos_mask_positions = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        query_decoder_causal_mask = torch.triu(torch.ones((max_len, max_len), device=device), diagonal=1)

        for i, seq in enumerate(query_sequences):
            seq_len = seq.length
            query_lengths[i] = seq_len
            query_T_obs[i] = seq.T
            query_domain_ids[i] = self.domains[seq.domain]
            
            times_tensor = torch.tensor(seq.times, dtype=torch.float32)

            query_event_times[i, 1:seq_len + 1] = times_tensor.to(device)
            query_inter_event_times[i, 1:seq_len + 1] = torch.tensor(seq.inter_times, dtype=torch.float32).to(device)
            # event_types[i, seq_len + 1:] = -1
            
            # Mask events (not first)
            if seq_len > 1:
                mask_candidates = torch.rand(seq_len - 1) < mask_prob
                query_decoder_mask_positions[i, 2:seq_len+1] = mask_candidates.float().to(device)
                query_decoder_eos_mask_positions[i, seq_len+1:] = 1.0

        # Prepare support set tensors

        support_event_times = torch.zeros(batch_size * support_size, max_len, device=device, dtype=torch.float32)
        support_inter_event_times = torch.zeros(batch_size * support_size, max_len, device=device, dtype=torch.float32)
        support_lengths = torch.zeros(batch_size * support_size, device=device, dtype=torch.long)
        support_T_obs = torch.zeros(batch_size * support_size, device=device, dtype=torch.float32)
        support_domain_ids = torch.zeros(batch_size * support_size, device=device, dtype=torch.long)
        support_encoder_eos_mask_positions = torch.zeros(batch_size * support_size, max_len, device=device, dtype=torch.float32)
        support_encoder_causal_mask = torch.triu(torch.ones((max_len, max_len), device=device), diagonal=1)
        support_decoder_mask_positions = torch.zeros(batch_size, max_len * support_size + support_size - 1, device=device, dtype=torch.float32)

        for i, support_set in enumerate(batch_support_sets):
            for j, seq in enumerate(support_set):
                idx = i * support_size + j
                seq_len = seq.length
                support_lengths[idx] = seq_len
                support_T_obs[idx] = seq.T
                support_domain_ids[idx] = self.domains[seq.domain]
                
                times_tensor = torch.tensor(seq.times, dtype=torch.float32)

                support_event_times[idx, 1:seq_len + 1] = times_tensor.to(device)
                support_inter_event_times[idx, 1:seq_len + 1] = torch.tensor(seq.inter_times, dtype=torch.float32).to(device)
                # event_types[idx, seq_len + 1:] = -1

                if seq_len > 1:
                    # No masking for support set
                    support_encoder_eos_mask_positions[idx, seq_len+1:] = 1.0
        
        # for support decoder mask positions, considering concatenated support sequences with EOS tokens in between
        # eos_positions = torch.arange(1, support_size + 1, device=device) * max_len - 1
        # support_decoder_mask_positions[:, eos_positions] = 1.0
        support_padding_mask = support_encoder_eos_mask_positions.view(batch_size, support_size, max_len)

        # Create output with EOS tokens inserted between sequences
        for i in range(support_size):
            start_idx = i * (max_len + 1)  # Each sequence takes max_len + 1 positions (including EOS after it)
            end_idx = start_idx + max_len
            
            # Copy padding mask for this sequence
            support_decoder_mask_positions[:, start_idx:end_idx] = support_padding_mask[:, i, :]
            
            # Add EOS separator after this sequence (except after the last one)
            if i < support_size - 1:
                support_decoder_mask_positions[:, end_idx] = 1.0

        return {
            'query_event_times': query_event_times,
            'query_inter_event_times': query_inter_event_times,
            'query_lengths': query_lengths,
            'query_T_obs': query_T_obs,
            'query_domain_ids': query_domain_ids,
            'query_decoder_mask_positions': query_decoder_mask_positions,
            'query_decoder_eos_mask_positions': query_decoder_eos_mask_positions,
            'query_decoder_causal_mask': query_decoder_causal_mask,
            'support_event_times': support_event_times,
            'support_inter_event_times': support_inter_event_times,
            'support_lengths': support_lengths,
            'support_T_obs': support_T_obs,
            'support_domain_ids': support_domain_ids,
            'support_encoder_eos_mask_positions': support_encoder_eos_mask_positions,
            'support_encoder_causal_mask': support_encoder_causal_mask,
            'support_decoder_mask_positions': support_decoder_mask_positions,
            'support_size': support_size
        }



    def get_fewshot_batch(self, sequences, indices, device):
        pass

        