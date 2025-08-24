import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pickle
import os
import json
import time
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Optional, Tuple
from sklearn.metrics import classification_report, confusion_matrix
from scipy.optimize import linear_sum_assignment
import warnings

warnings.filterwarnings('ignore')

class EventSequence:
    """Class to handle event sequence data - same as SuF model for consistency"""
    def __init__(self, events: List[Dict]):
        self.events = events
        self.times = [e['time_since_start'] for e in events]
        self.types = [e['type_event'] for e in events]
        self.inter_times = [e['time_since_last_event'] for e in events]
        self.length = len(events)
        self.max_time = max(self.times) if self.times else 0.0

class TPPDataLoader:
    """Data loader compatible with both SuF and baseline models"""
    
    def __init__(self, data_dir: str, dataset_name: str, device: str = 'cpu'):
        self.data_dir = data_dir
        self.dataset_name = dataset_name
        self.device = device
        self.train_data = None
        self.dev_data = None
        self.test_data = None
        self.num_event_types = 0
        self.max_sequence_length = 0
        self.max_time_horizon = 0.0
        
    def load_data(self):
        """Load and pre-process data"""
        print(f"Loading {self.dataset_name} dataset for baseline models...")
        
        # Load pickle files
        train_path = os.path.join(self.data_dir, self.dataset_name, 'train.pkl')
        dev_path = os.path.join(self.data_dir, self.dataset_name, 'dev.pkl')
        test_path = os.path.join(self.data_dir, self.dataset_name, 'test.pkl')
        
        with open(train_path, 'rb') as f:
            train_dict = pickle.load(f)
        with open(dev_path, 'rb') as f:
            dev_dict = pickle.load(f)
        with open(test_path, 'rb') as f:
            test_dict = pickle.load(f)
        
        # Extract sequences from dictionary format
        train_raw = train_dict['train'] if 'train' in train_dict else train_dict['sequences']
        dev_raw = dev_dict['dev'] if 'dev' in dev_dict else dev_dict.get('valid', dev_dict.get('sequences', []))
        test_raw = test_dict['test'] if 'test' in test_dict else test_dict['sequences']
        
        # Get number of event types
        self.num_event_types = train_dict.get('dim_process', 
                                            dev_dict.get('dim_process', 
                                                        test_dict.get('dim_process', 10)))
        
        print(f"Number of event types: {self.num_event_types}")
        print(f"Train sequences: {len(train_raw)}")
        print(f"Dev sequences: {len(dev_raw)}")
        print(f"Test sequences: {len(test_raw)}")
        
        # Convert to EventSequence objects
        self.train_data = [self._parse_sequence(seq) for seq in train_raw]
        self.dev_data = [self._parse_sequence(seq) for seq in dev_raw]
        self.test_data = [self._parse_sequence(seq) for seq in test_raw]
        
        # Compute dataset statistics
        self._compute_statistics()
        
        print(f"Dataset loaded:")
        print(f"  Train sequences: {len(self.train_data)}")
        print(f"  Dev sequences: {len(self.dev_data)}")
        print(f"  Test sequences: {len(self.test_data)}")
        print(f"  Event types: {self.num_event_types}")
        print(f"  Max sequence length: {self.max_sequence_length}")
        print(f"  Max time horizon: {self.max_time_horizon:.4f}")

    def _parse_sequence(self, seq_data):
        """Parse sequence data - same logic as SuF model"""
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

    def get_batch(self, sequences, indices, device):
        """Create batch from sequences for baseline models"""
        batch_sequences = [sequences[i] for i in indices if sequences[i].length > 1]
        
        if not batch_sequences:
            return None, None, None
        
        batch_size = len(batch_sequences)
        max_len = max(seq.length for seq in batch_sequences)
        
        # Initialize tensors
        event_times = torch.zeros(batch_size, max_len, device=device, dtype=torch.float32)
        event_types = torch.zeros(batch_size, max_len, device=device, dtype=torch.long)
        lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
        
        for i, seq in enumerate(batch_sequences):
            seq_len = seq.length
            lengths[i] = seq_len
            
            times_tensor = torch.tensor(seq.times, dtype=torch.float32)
            types_tensor = torch.tensor(seq.types, dtype=torch.long)
            
            event_times[i, :seq_len] = times_tensor.to(device)
            event_types[i, :seq_len] = types_tensor.to(device)
        
        return event_times, event_types, lengths

# Baseline Model Implementations

class RMTPPModel(nn.Module):
    """Recurrent Marked Temporal Point Process (RMTPP)"""
    
    def __init__(self, num_event_types: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        
        # Embeddings
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim)
        
        # RNN layer
        self.rnn = nn.LSTM(hidden_dim + 1, hidden_dim, batch_first=True, dropout=dropout)
        
        # Output layers
        self.intensity_layer = nn.Linear(hidden_dim, 1)
        self.type_layer = nn.Linear(hidden_dim, num_event_types)
        
    def forward(self, event_times, event_types, lengths):
        batch_size, seq_len = event_times.shape
        
        # Compute inter-event times
        inter_times = torch.zeros_like(event_times)
        inter_times[:, 1:] = event_times[:, 1:] - event_times[:, :-1]
        
        # Embeddings
        type_emb = self.type_embedding(event_types)
        
        # Combine with time
        inputs = torch.cat([type_emb, inter_times.unsqueeze(-1)], dim=-1)
        
        # RNN forward pass
        rnn_out, _ = self.rnn(inputs)
        
        # Predictions
        intensity = F.softplus(self.intensity_layer(rnn_out))
        type_logits = self.type_layer(rnn_out)
        
        return intensity, type_logits

class NHPModel(nn.Module):
    """Neural Hawkes Process (NHP)"""
    
    def __init__(self, num_event_types: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        
        # Embeddings
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim)
        
        # RNN for history encoding
        self.rnn = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, dropout=dropout)
        
        # Hawkes process parameters
        self.base_intensity = nn.Parameter(torch.ones(num_event_types) * 0.1)
        self.alpha = nn.Linear(hidden_dim, num_event_types)  # influence matrix
        self.beta = nn.Parameter(torch.ones(num_event_types) * 1.0)  # decay parameters
        
        # Type prediction
        self.type_layer = nn.Linear(hidden_dim, num_event_types)
        
    def forward(self, event_times, event_types, lengths):
        batch_size, seq_len = event_times.shape
        
        # Type embeddings
        type_emb = self.type_embedding(event_types)
        
        # RNN forward pass
        hidden_states, _ = self.rnn(type_emb)
        
        # Compute intensities using Hawkes process
        intensities = self._compute_hawkes_intensity(event_times, event_types, hidden_states)
        
        # Type predictions
        type_logits = self.type_layer(hidden_states)
        
        return intensities, type_logits
    
    def _compute_hawkes_intensity(self, event_times, event_types, hidden_states):
        batch_size, seq_len, _ = hidden_states.shape
        
        # Base intensity
        base = self.base_intensity.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1)
        
        # Compute influence from past events
        influence = torch.zeros_like(base)
        
        for i in range(1, seq_len):
            # Get influence weights from hidden states
            alpha_weights = F.softplus(self.alpha(hidden_states[:, :i]))  # [batch, i, num_types]
            
            # Time differences
            time_diffs = event_times[:, i:i+1] - event_times[:, :i]  # [batch, i]
            time_diffs = time_diffs.clamp(min=1e-8)
            
            # Decay
            decay = torch.exp(-self.beta.unsqueeze(0).unsqueeze(0) * time_diffs.unsqueeze(-1))
            
            # Sum influence
            for k in range(self.num_event_types):
                type_mask = (event_types[:, :i] == k + 1).float().unsqueeze(-1)
                influence[:, i, k] = torch.sum(alpha_weights[:, :, k:k+1] * type_mask * decay[:, :, k:k+1], dim=1).squeeze()
        
        total_intensity = base + influence
        return total_intensity.sum(dim=-1, keepdim=True)  # Sum over event types

class FullyNNModel(nn.Module):
    """Fully Neural Network TPP"""
    
    def __init__(self, num_event_types: int, hidden_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        
        # Embeddings
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim)
        
        # Time embedding
        self.time_embedding = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # History encoder
        self.history_encoder = nn.LSTM(hidden_dim * 2, hidden_dim, batch_first=True, dropout=dropout)
        
        # Intensity network
        self.intensity_net = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )
        
        # Type predictor
        self.type_layer = nn.Linear(hidden_dim, num_event_types)
        
    def forward(self, event_times, event_types, lengths):
        batch_size, seq_len = event_times.shape
        
        # Embeddings
        type_emb = self.type_embedding(event_types)
        time_emb = self.time_embedding(event_times.unsqueeze(-1))
        
        # Combined embedding
        combined_emb = torch.cat([type_emb, time_emb], dim=-1)
        
        # History encoding
        history_states, _ = self.history_encoder(combined_emb)
        
        # For next event prediction, we need current time embedding
        current_time_emb = time_emb
        
        # Combine history and current time for intensity
        intensity_input = torch.cat([history_states, current_time_emb], dim=-1)
        intensity = self.intensity_net(intensity_input)
        
        # Type prediction
        type_logits = self.type_layer(history_states)
        
        return intensity, type_logits

class SAHPModel(nn.Module):
    """Self-Attentive Hawkes Process (SAHP)"""
    
    def __init__(self, num_event_types: int, hidden_dim: int = 64, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        
        # Embeddings
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim)
        
        # Time embedding
        self.time_embedding = nn.Linear(1, hidden_dim)
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        
        # Output layers
        self.intensity_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )
        
        self.type_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_event_types)
        )
        
    def forward(self, event_times, event_types, lengths):
        batch_size, seq_len = event_times.shape
        
        # Embeddings
        type_emb = self.type_embedding(event_types)
        time_emb = self.time_embedding(event_times.unsqueeze(-1))
        
        # Combined embedding
        combined_emb = torch.cat([type_emb, time_emb], dim=-1)
        
        # Create attention mask
        max_len = seq_len
        attention_mask = torch.zeros(batch_size, max_len, dtype=torch.bool, device=event_times.device)
        for i, length in enumerate(lengths):
            attention_mask[i, length:] = True
        
        # Self-attention
        attended, _ = self.attention(
            combined_emb, combined_emb, combined_emb,
            key_padding_mask=attention_mask
        )
        
        # Residual connection and layer norm
        output = self.layer_norm(attended + combined_emb)
        
        # Predictions
        intensity = self.intensity_layer(output)
        type_logits = self.type_layer(output)
        
        return intensity, type_logits

class THPModel(nn.Module):
    """Transformer Hawkes Process (THP)"""
    
    def __init__(self, num_event_types: int, hidden_dim: int = 64, num_heads: int = 4, 
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.num_event_types = num_event_types
        self.hidden_dim = hidden_dim
        
        # Embeddings
        self.type_embedding = nn.Embedding(num_event_types + 1, hidden_dim)
        
        # Positional/time encoding
        self.time_encoding = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim * 2,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Output layers
        self.intensity_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )
        
        self.type_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_event_types)
        )
        
    def forward(self, event_times, event_types, lengths):
        batch_size, seq_len = event_times.shape
        
        # Embeddings
        type_emb = self.type_embedding(event_types)
        time_emb = self.time_encoding(event_times.unsqueeze(-1))
        
        # Combined embedding
        combined_emb = torch.cat([type_emb, time_emb], dim=-1)
        
        # Create padding mask
        padding_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=event_times.device)
        for i, length in enumerate(lengths):
            padding_mask[i, length:] = True
        
        # Transformer encoding
        encoded = self.transformer_encoder(combined_emb, src_key_padding_mask=padding_mask)
        
        # Predictions
        intensity = self.intensity_layer(encoded)
        type_logits = self.type_layer(encoded)
        
        return intensity, type_logits

# Baseline Model Trainer

class BaselineModelTrainer:
    """Trainer for baseline TPP models"""
    
    def __init__(self, model, model_name: str, device: str, config: dict):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.config = config
        
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config['scheduler_step'],
            gamma=config['scheduler_gamma']
        )
        
        self.best_dev_loss = float('inf')
        self.train_history = []
        self.results_dir = config['results_dir']
        
    def compute_loss(self, intensity, type_logits, event_times, event_types, lengths):
        """Compute loss for baseline models"""
        batch_size = event_times.shape[0]
        total_loss = 0.0
        
        for i in range(batch_size):
            seq_len = lengths[i].item()
            if seq_len <= 1:
                continue
            
            # Get sequence data
            seq_times = event_times[i, :seq_len]
            seq_types = event_types[i, :seq_len]
            seq_intensity = intensity[i, :seq_len-1]  # Predict next events
            seq_type_logits = type_logits[i, :seq_len-1]
            
            # Time prediction loss (intensity-based)
            inter_times = seq_times[1:] - seq_times[:-1]
            time_loss = -torch.sum(torch.log(seq_intensity.squeeze() + 1e-8) - seq_intensity.squeeze() * inter_times)
            
            # Type prediction loss
            target_types = seq_types[1:] - 1  # Convert to 0-indexed
            type_loss = F.cross_entropy(seq_type_logits, target_types, ignore_index=-1)
            
            total_loss += time_loss + type_loss
        
        return total_loss / batch_size if batch_size > 0 else torch.tensor(0.0, device=self.device)
    
    def train_epoch(self, loader: TPPDataLoader, batch_size: int):
        """Train one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        # Get valid sequences
        train_sequences = [seq for seq in loader.train_data if seq.length > 1]
        indices = np.random.permutation(len(train_sequences))
        
        for i in range(0, len(train_sequences), batch_size):
            batch_indices = indices[i:i+batch_size]
            
            # Get batch
            event_times, event_types, lengths = loader.get_batch(
                train_sequences, batch_indices, self.device
            )
            
            if event_times is None:
                continue
            
            self.optimizer.zero_grad()
            
            # Forward pass
            intensity, type_logits = self.model(event_times, event_types, lengths)
            
            # Compute loss
            loss = self.compute_loss(intensity, type_logits, event_times, event_types, lengths)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / max(num_batches, 1)
    
    def evaluate(self, loader: TPPDataLoader, data_type: str = 'dev', batch_size: int = 32):
        """Evaluate model"""
        self.model.eval()
        
        if data_type == 'dev':
            sequences = loader.dev_data
        else:
            sequences = loader.test_data
        
        total_loss = 0.0
        all_true_types = []
        all_pred_types = []
        all_true_times = []
        all_pred_times = []
        
        valid_sequences = [seq for seq in sequences if seq.length > 1]
        
        with torch.no_grad():
            for i in range(0, len(valid_sequences), batch_size):
                batch_sequences = valid_sequences[i:i+batch_size]
                batch_indices = list(range(len(batch_sequences)))
                
                event_times, event_types, lengths = loader.get_batch(
                    batch_sequences, batch_indices, self.device
                )
                
                if event_times is None:
                    continue
                
                # Forward pass
                intensity, type_logits = self.model(event_times, event_types, lengths)
                
                # Compute loss
                loss = self.compute_loss(intensity, type_logits, event_times, event_types, lengths)
                total_loss += loss.item()
                
                # Collect predictions
                for j, seq in enumerate(batch_sequences):
                    seq_len = lengths[j].item()
                    if seq_len <= 1:
                        continue
                    
                    # Sample a few predictions per sequence
                    sample_indices = np.random.choice(
                        seq_len - 1, 
                        min(3, seq_len - 1), 
                        replace=False
                    )
                    
                    for k in sample_indices:
                        # True values
                        true_type = event_types[j, k+1].item()
                        true_time = (event_times[j, k+1] - event_times[j, k]).item()
                        
                        # Predictions
                        pred_type = torch.argmax(type_logits[j, k]).item() + 1
                        pred_time = 1.0 / (intensity[j, k].item() + 1e-8)  # Convert intensity to time
                        
                        all_true_types.append(true_type)
                        all_pred_types.append(pred_type)
                        all_true_times.append(true_time)
                        all_pred_times.append(pred_time)
        
        # Compute metrics
        avg_loss = total_loss / max(len(valid_sequences) // batch_size, 1)
        
        if all_true_times:
            time_rmse = np.sqrt(np.mean((np.array(all_true_times) - np.array(all_pred_times))**2))
            type_accuracy = np.mean(np.array(all_true_types) == np.array(all_pred_types))
        else:
            time_rmse = 0.0
            type_accuracy = 0.0
        
        return {
            'loss': avg_loss,
            'time_rmse': time_rmse,
            'type_accuracy': type_accuracy,
            'type_error_rate': 1.0 - type_accuracy,
            'log_likelihood': -avg_loss,
            'true_types': all_true_types,
            'pred_types': all_pred_types,
            'true_times': all_true_times,
            'pred_times': all_pred_times
        }
    
    def train(self, loader: TPPDataLoader, num_epochs: int, batch_size: int):
        """Training loop"""
        print(f"Training {self.model_name} model...")
        
        for epoch in range(num_epochs):
            # Train
            train_loss = self.train_epoch(loader, batch_size)
            
            # Evaluate
            if epoch % self.config['eval_interval'] == 0:
                dev_metrics = self.evaluate(loader, 'dev', batch_size)
                dev_loss = dev_metrics['loss']
            else:
                dev_loss = train_loss
                dev_metrics = {'loss': dev_loss, 'time_rmse': 0.0, 'type_error_rate': 0.0, 'log_likelihood': -dev_loss}
            
            # Record history
            self.train_history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'dev_loss': dev_loss,
                'dev_time_rmse': dev_metrics['time_rmse'],
                'dev_type_error': dev_metrics['type_error_rate'],
                'dev_log_likelihood': dev_metrics['log_likelihood']
            })
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Save best model
            if dev_loss < self.best_dev_loss:
                self.best_dev_loss = dev_loss
                model_path = os.path.join(self.results_dir, f'best_{self.model_name}_{self.config["dataset_name"]}.pth')
                torch.save(self.model.state_dict(), model_path)
            
            # Print progress
            if epoch % self.config['print_interval'] == 0:
                print(f"Epoch {epoch:3d} | {self.model_name} | Train Loss: {train_loss:.4f} | Dev Loss: {dev_loss:.4f}")
        
        print(f"{self.model_name} training completed! Best dev loss: {self.best_dev_loss:.4f}")

# Plotting functions (same as SuF model for consistency)

def plot_and_save_loss_curves(history: List[Dict], results_dir: str, model_name: str, dataset_name: str):
    """Plots and saves the training and validation loss curves."""
    epochs = [h['epoch'] for h in history]
    train_losses = [h['train_loss'] for h in history]
    dev_losses = [h['dev_loss'] for h in history]
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, dev_losses, label='Dev Loss')
    plt.title(f'Training and Validation Loss - {model_name} - {dataset_name}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, f'loss_curves_{model_name}_{dataset_name}.png'))
    plt.close()

def plot_confusion_matrix(true_types: List[int], pred_types: List[int], num_event_types: int, 
                         results_dir: str, model_name: str, dataset_name: str):
    """Plots and saves the confusion matrix for event type prediction."""
    if not true_types or not pred_types:
        print(f"Warning: No type prediction data available for confusion matrix - {model_name}.")
        return

    cm = confusion_matrix(true_types, pred_types, labels=range(1, num_event_types + 1))
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(1, num_event_types + 1), 
                yticklabels=range(1, num_event_types + 1))
    plt.title(f'Event Type Confusion Matrix - {model_name} - {dataset_name}')
    plt.xlabel('Predicted Type')
    plt.ylabel('True Type')
    plt.savefig(os.path.join(results_dir, f'confusion_matrix_{model_name}_{dataset_name}.png'))
    plt.close()

def plot_time_prediction_scatter(true_times: List[float], pred_times: List[float], 
                                results_dir: str, model_name: str, dataset_name: str):
    """Plots and saves a scatter plot of predicted vs. true event times."""
    if not true_times or not pred_times:
        print(f"Warning: No time prediction data available for scatter plot - {model_name}.")
        return

    plt.figure(figsize=(8, 8))
    plt.scatter(true_times, pred_times, alpha=0.5)
    
    min_val = min(min(true_times), min(pred_times))
    max_val = max(max(true_times), max(pred_times))
    
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    
    plt.title(f'Predicted vs. True Inter-Event Times - {model_name} - {dataset_name}')
    plt.xlabel('True Inter-Event Time')
    plt.ylabel('Predicted Inter-Event Time')
    plt.grid(True)
    plt.savefig(os.path.join(results_dir, f'time_scatter_plot_{model_name}_{dataset_name}.png'))
    plt.close()

def compute_optimal_transport_distance_simple(pred_sequences: List[EventSequence], 
                                            true_sequences: List[EventSequence]) -> float:
    """Simple OTD computation for baseline comparison"""
    def sequence_features(seq):
        if seq.length == 0:
            return np.zeros(3)
        
        times = np.array(seq.times)
        return np.array([
            seq.length,
            times[-1] if len(times) > 0 else 0,
            np.mean(np.diff(times)) if len(times) > 1 else 0
        ])
    
    # Sample sequences for speed
    max_samples = 50
    pred_sample = pred_sequences[:max_samples]
    true_sample = true_sequences[:max_samples]
    
    pred_features = np.array([sequence_features(seq) for seq in pred_sample])
    true_features = np.array([sequence_features(seq) for seq in true_sample])
    
    from scipy.spatial.distance import cdist
    dist_matrix = cdist(pred_features, true_features, metric='euclidean')
    
    row_ind, col_ind = linear_sum_assignment(dist_matrix)
    otd = dist_matrix[row_ind, col_ind].mean()
    
    return otd

# Simple sequence generator for baseline models
class BaselineGenerator:
    """Simple sequence generator for baseline TPP models"""
    
    def __init__(self, model, device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
    
    def generate_sequence(self, max_length: int = 30, max_time: float = 10.0, start_type: int = 1) -> EventSequence:
        """Generate a single sequence using the trained model"""
        events = []
        current_time = 0.01
        
        # Start with initial event
        events.append({
            'idx_event': 1,
            'type_event': start_type,
            'time_since_start': current_time,
            'time_since_last_event': 0.0
        })
        
        with torch.no_grad():
            for i in range(1, max_length):
                if current_time >= max_time:
                    break
                
                # Prepare history
                times = [e['time_since_start'] for e in events]
                types = [e['type_event'] for e in events]
                
                event_times = torch.tensor([times], device=self.device)
                event_types = torch.tensor([types], device=self.device)
                lengths = torch.tensor([len(times)], device=self.device)
                
                try:
                    # Forward pass
                    intensity, type_logits = self.model(event_times, event_types, lengths)
                    
                    # Sample next event time using intensity
                    current_intensity = intensity[0, -1, 0].item()
                    next_inter_time = np.random.exponential(1.0 / max(current_intensity, 0.01))
                    next_time = current_time + next_inter_time
                    
                    if next_time >= max_time:
                        break
                    
                    # Sample next event type
                    type_probs = F.softmax(type_logits[0, -1], dim=-1)
                    next_type = torch.multinomial(type_probs, 1).item() + 1
                    
                    # Add event
                    events.append({
                        'idx_event': i + 1,
                        'type_event': next_type,
                        'time_since_start': next_time,
                        'time_since_last_event': next_inter_time
                    })
                    
                    current_time = next_time
                    
                except Exception as e:
                    break
        
        return EventSequence(events)
    
    def generate_sequences(self, num_sequences: int, **kwargs) -> List[EventSequence]:
        """Generate multiple sequences"""
        sequences = []
        for i in range(num_sequences):
            try:
                seq = self.generate_sequence(**kwargs)
                if seq.length > 1:
                    sequences.append(seq)
            except Exception:
                continue
        return sequences

# Main baseline experiment runner

def run_baseline_experiment(model_class, model_name: str, config: dict):
    """Run experiment for a single baseline model"""
    print(f"\n{'='*60}")
    print(f"RUNNING {model_name.upper()} BASELINE EXPERIMENT")
    print(f"{'='*60}")
    
    # Load data
    loader = TPPDataLoader(config['data_dir'], config['dataset_name'], config['device'])
    loader.load_data()
    
    # Initialize model
    device = config['device']
    print(f"Using device: {device}")
    
    model = model_class(
        num_event_types=loader.num_event_types,
        hidden_dim=config['hidden_dim'],
        dropout=config['dropout']
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    trainer = BaselineModelTrainer(model, model_name, device, config)
    trainer.train(
        loader=loader,
        num_epochs=config['num_epochs'],
        batch_size=config['batch_size']
    )
    
    # Load best model
    model_path = os.path.join(config['results_dir'], f'best_{model_name}_{config["dataset_name"]}.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
    else:
        print(f"Warning: Best model checkpoint not found for {model_name}.")
    
    # Evaluate on test set
    print(f"\nEvaluating {model_name} on test set...")
    test_metrics = trainer.evaluate(loader, 'test', config['batch_size'])
    
    print(f"\n{model_name.upper()} TEST SET RESULTS:")
    print(f"  Time RMSE: {test_metrics['time_rmse']:.4f}")
    print(f"  Type Error Rate: {test_metrics['type_error_rate']:.4f}")
    print(f"  Log-likelihood: {test_metrics['log_likelihood']:.4f}")
    
    # Generate sequences
    print(f"\nGenerating sequences with {model_name}...")
    generator = BaselineGenerator(model, device)
    
    try:
        generated_sequences = generator.generate_sequences(
            num_sequences=min(30, len(loader.test_data)),
            max_length=min(30, loader.max_sequence_length),
            max_time=loader.max_time_horizon
        )
        
        # Compute OTD
        if generated_sequences:
            otd = compute_optimal_transport_distance_simple(generated_sequences, loader.test_data[:50])
            print(f"  Optimal Transport Distance: {otd:.4f}")
        else:
            otd = float('inf')
            print(f"  Warning: No valid sequences generated for {model_name}")
    
    except Exception as e:
        print(f"  Error in sequence generation for {model_name}: {e}")
        otd = float('inf')
        generated_sequences = []
    
    # Save results
    results = {
        'model_name': model_name,
        'dataset': config['dataset_name'],
        'test_metrics': test_metrics,
        'otd': otd,
        'model_config': {
            'num_event_types': loader.num_event_types,
            'max_time_horizon': loader.max_time_horizon,
            'max_sequence_length': loader.max_sequence_length,
            'hidden_dim': config['hidden_dim']
        },
        'train_history': trainer.train_history
    }
    
    # Save individual model results
    results_file = os.path.join(config['results_dir'], f'{model_name}_results_{config["dataset_name"]}.json')
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=4, default=str)
    print(f"Results saved to {results_file}")
    
    # Generate plots
    print(f"Generating plots for {model_name}...")
    try:
        plot_and_save_loss_curves(trainer.train_history, config['results_dir'], model_name, config['dataset_name'])
        plot_confusion_matrix(test_metrics['true_types'], test_metrics['pred_types'], 
                            loader.num_event_types, config['results_dir'], model_name, config['dataset_name'])
        plot_time_prediction_scatter(test_metrics['true_times'], test_metrics['pred_times'], 
                                   config['results_dir'], model_name, config['dataset_name'])
        print(f"Plots saved for {model_name}")
    except Exception as e:
        print(f"Error generating plots for {model_name}: {e}")
    
    return results

def run_all_baselines(config: dict):
    """Run all baseline experiments"""
    print("🚀 TEMPORAL POINT PROCESS BASELINE BENCHMARKING")
    print("="*80)
    
    # Create results directory
    os.makedirs(config['results_dir'], exist_ok=True)
    
    # Define baseline models
    baseline_models = [
        (RMTPPModel, "RMTPP"),
        (NHPModel, "NHP"),
        (FullyNNModel, "FullyNN"),
        (SAHPModel, "SAHP"),
        (THPModel, "THP")
    ]
    
    all_results = {}
    
    for model_class, model_name in baseline_models:
        try:
            start_time = time.time()
            results = run_baseline_experiment(model_class, model_name, config)
            end_time = time.time()
            
            results['training_time'] = end_time - start_time
            all_results[model_name] = results
            
            print(f"✅ {model_name} completed in {end_time - start_time:.2f} seconds")
            
        except Exception as e:
            print(f"❌ Error running {model_name}: {e}")
            import traceback
            traceback.print_exc()
            
            # Store error information
            all_results[model_name] = {
                'error': str(e),
                'model_name': model_name,
                'dataset': config['dataset_name']
            }
    
    # Save combined results
    combined_results = {
        'dataset': config['dataset_name'],
        'config': config,
        'models': all_results,
        'summary': {}
    }
    
    # Create summary comparison
    valid_results = {k: v for k, v in all_results.items() if 'error' not in v}
    
    if valid_results:
        print(f"\n📊 BASELINE COMPARISON SUMMARY - {config['dataset_name'].upper()}")
        print("-" * 80)
        print(f"{'Model':<12} {'Time RMSE':<12} {'Type Err':<10} {'Log-Like':<12} {'OTD':<10} {'Time(s)':<10}")
        print("-" * 80)
        
        for model_name, results in valid_results.items():
            metrics = results['test_metrics']
            time_rmse = metrics['time_rmse']
            type_err = metrics['type_error_rate']
            log_like = metrics['log_likelihood']
            otd = results['otd']
            train_time = results.get('training_time', 0)
            
            print(f"{model_name:<12} {time_rmse:<12.4f} {type_err:<10.4f} "
                  f"{log_like:<12.4f} {otd:<10.4f} {train_time:<10.1f}")
            
            # Store in summary
            combined_results['summary'][model_name] = {
                'time_rmse': time_rmse,
                'type_error_rate': type_err,
                'log_likelihood': log_like,
                'otd': otd,
                'training_time': train_time
            }
        
        print("-" * 80)
        
        # Find best models
        best_time_model = min(valid_results.keys(), 
                            key=lambda x: valid_results[x]['test_metrics']['time_rmse'])
        best_type_model = min(valid_results.keys(), 
                            key=lambda x: valid_results[x]['test_metrics']['type_error_rate'])
        best_ll_model = max(valid_results.keys(), 
                          key=lambda x: valid_results[x]['test_metrics']['log_likelihood'])
        
        print(f"\n🏆 BEST PERFORMING MODELS:")
        print(f"  Best Time Prediction: {best_time_model}")
        print(f"  Best Type Prediction: {best_type_model}")
        print(f"  Best Log-Likelihood: {best_ll_model}")
        
        combined_results['best_models'] = {
            'time_prediction': best_time_model,
            'type_prediction': best_type_model,
            'log_likelihood': best_ll_model
        }
    
    # Save combined results
    combined_file = os.path.join(config['results_dir'], f'baseline_comparison_{config["dataset_name"]}.json')
    with open(combined_file, 'w') as f:
        json.dump(combined_results, f, indent=4, default=str)
    print(f"\n💾 Combined results saved to {combined_file}")
    
    return combined_results

def create_baseline_config():
    """Create configuration for baseline experiments"""
    return {
        # Data settings
        'data_dir': 'data',
        'dataset_name': 'taxi',  # Change this to match your dataset
        'results_dir': 'results/baseline_tpp_models',
        
        # Model architecture
        'hidden_dim': 64,  # Smaller for faster training
        'dropout': 0.1,
        
        # Training parameters
        'num_epochs': 10,
        'batch_size': 32,
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'scheduler_step': 10,
        'scheduler_gamma': 0.8,
        
        # Evaluation settings
        'eval_interval': 5,
        'print_interval': 5,
        
        # Device
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'random_seed': 42
    }

if __name__ == "__main__":
    print("📊 TPP BASELINE MODELS BENCHMARKING")
    print("="*50)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Configuration
    config = create_baseline_config()
    
    print(f"Configuration:")
    print(f"  Dataset: {config['dataset_name']}")
    print(f"  Device: {config['device']}")
    print(f"  Hidden Dim: {config['hidden_dim']}")
    print(f"  Epochs: {config['num_epochs']}")
    print(f"  Batch Size: {config['batch_size']}")
    print(f"  Results Dir: {config['results_dir']}")
    
    try:
        # Run all baseline experiments
        start_time = time.time()
        
        results = run_all_baselines(config)
        
        end_time = time.time()
        total_time = end_time - start_time
        
        print(f"\n⏱️  Total benchmarking time: {total_time:.2f} seconds")
        print(f"✅ BASELINE BENCHMARKING COMPLETED!")
        print(f"📁 All results saved to: {config['results_dir']}")
        
        # Print final summary
        if 'summary' in results and results['summary']:
            print(f"\n🎯 FINAL BASELINE RANKING:")
            sorted_models = sorted(results['summary'].items(), 
                                 key=lambda x: x[1]['time_rmse'])
            for i, (model, metrics) in enumerate(sorted_models, 1):
                print(f"  {i}. {model}: RMSE={metrics['time_rmse']:.4f}, "
                      f"Type Err={metrics['type_error_rate']:.4f}")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*50)
    print("BASELINE BENCHMARKING FINISHED")
    print("="*50)