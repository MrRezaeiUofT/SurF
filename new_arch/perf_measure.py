import json
import torch
from fvcore.nn import FlopCountAnalysis, parameter_count_table
from torch.utils.flop_counter import FlopCounterMode
import numpy as np

from model import SurFModel
from trainer import MultiDomainTPPDataLoader
import torch.optim as optim
from trainer import SurFTrainer
from torch.nn.attention import SDPBackend, sdpa_kernel

base_path = "/home/tejasb/projects/aip-rahulgk/tejasb/foundation_modeling/model_scaling/large/"

config = {}
with open(base_path + "config.json", 'r') as f:
    config = json.load(f)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = SurFModel(
    num_types=config["num_types"],
    time_embedding_dim=config["time_embedding_dim"],
    type_embedding_dim=config["type_embedding_dim"],
    pred_net_hidden_dim=config["pred_net_hidden_dim"],
    transformer_ff_dim=config["transformer_ff_dim"],
    transformer_layers=config["transformer_layers"],
    transformer_heads=config["transformer_heads"],
    dropout=config["dropout"],
    epsilon=config["epsilon"],
)
m.load_state_dict(torch.load(f"{base_path}pretrained_foundation.pth", map_location=device))
m.to(device)

################# FLOPS MEASUREMENT #################

m.eval()
# take 32 samples each from sequences of length 20, 40, 60, 80, 100

# for i in range(20, 120, 20):
#      abs_time_seq = torch.abs(torch.randn(32, i, 1)).to(device) 
#      inter_time_seq = torch.abs(torch.randn(32, i, 1)).to(device)
#      type_seq = torch.randint(0, config["num_types"], (32, i)).to(device)
#      causal_mask = torch.triu(torch.ones((i, i ), device=device), diagonal=1).bool()
#      inputs = (abs_time_seq, inter_time_seq, type_seq, causal_mask)
#      flops = FlopCountAnalysis(m, inputs)
#      print(f"FLOPs for sequence length {i}: {flops.total()/1e9} GFLOPs")

for i in range(20, 120, 20):
    abs_time_seq = torch.abs(torch.randn(32, i, 1)).to(device) 
    inter_time_seq = torch.abs(torch.randn(32, i, 1)).to(device)
    type_seq = torch.randint(0, config["num_types"], (32, i)).to(device)
    causal_mask = torch.triu(torch.ones((i, i), device=device), diagonal=1).bool()
    
    inputs = (abs_time_seq, inter_time_seq, type_seq, causal_mask)

    flop_counter = FlopCounterMode(m, display=False)
    
    with flop_counter:
        m(abs_time_seq, inter_time_seq, type_seq, causal_mask)
        
    total_flops = flop_counter.get_total_flops()
    print(f"Sequence Length {i}: {total_flops/1e9:.4f} GFLOPs")

################# MEMORY MEASUREMENT #################

loader = MultiDomainTPPDataLoader(config['data_dir'], config['device'], config['random_seed'], config.get("dataset_fraction", 1.0))
# Load domains
loaded_domains = []
for domain_name in config['domains']:
    if loader.load_domain(domain_name):
        loaded_domains.append(domain_name)

print(f"\nLoaded {len(loaded_domains)} domains: {', '.join(loaded_domains)}")

trainer = SurFTrainer(m, loader, device, config, False)

# warm up memory
trainer.record_one_training_batch_memory()

mem_allocated = trainer.record_one_training_batch_memory()

print(f"Memory allocated for one training batch: {mem_allocated / (1024 ** 3)} GB")
