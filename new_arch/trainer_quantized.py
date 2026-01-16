from model_quantized import QuantizedSurFModel
import os
import json
import time
import torch
import hydra
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
import numpy as np
import torch.optim as optim
from data import MultiDomainTPPDataLoader, EventSequence
from tqdm import tqdm
from typing import Tuple, List, Dict, Any
from trainer import SurFTrainer

class QuantizedSurFTrainer(SurFTrainer):
    def __init__(self, model: QuantizedSurFModel, loader: MultiDomainTPPDataLoader, device: str, config: dict):
        super().__init__(model, loader, device, config)
        self.training_history['pretrain']['vq_loss'] = []
        self.training_history['pretrain']['dev_vq_loss'] = []
    
    def pretrain_epoch(self, batch_size: int, mask_prob: float = 0.15):
        """Pre-training epoch"""

        self.model.train()
        
        combined_data = self.loader.get_combined_data('train')
        indices = np.random.permutation(len(combined_data))
        
        total_time_loss = 0.0
        total_type_loss = 0.0
        total_forecast_loss = 0.0
        total_combined_loss = 0.0
        total_vq_loss = 0.0
        num_batches = 0
        
        loss_type = self.config.get('loss_type', 'mle')

        # create causal mask
        causal_mask = torch.triu(torch.ones((self.loader.max_seq_length +1, self.loader.max_seq_length +1), device=self.device), diagonal=1).bool()

        pbar = tqdm(range(0, len(combined_data), batch_size), desc="Pre-training Batches") 
        for i in pbar:
            batch_indices = indices[i:i+batch_size]
            
            batch_data = self.loader.create_masked_batch(
                combined_data, batch_indices, self.device, mask_prob
            )
            
            if batch_data is None:
                continue

            event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, mask_positions, eos_mask_positions = batch_data

            if mask_positions is None and eos_mask_positions is None:
                src_key_padding_mask = None
            elif mask_positions is not None and eos_mask_positions is None:
                src_key_padding_mask = mask_positions
            elif mask_positions is None and eos_mask_positions is not None:
                src_key_padding_mask = eos_mask_positions
            else:
                src_key_padding_mask = mask_positions * eos_mask_positions
            
            # event_times = event_times.to(self.device)
            # inter_event_times = inter_event_times.to(self.device)
            # event_types = event_types.to(self.device)
            # domain_ids = domain_ids.to(self.device)
            # lengths = lengths.to(self.device)
            # T_obs = T_obs.to(self.device)
            # mask_positions = mask_positions.to(self.device)
            # eos_mask_positions = eos_mask_positions.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            
            # Forward
            type_logits, intensity, vq_loss = self.model(
                event_times.unsqueeze(-1), inter_event_times.unsqueeze(-1), event_types, causal_mask, src_key_padding_mask
            )

            
            intensity = intensity.clamp(min=self.epsilon).squeeze(-1)

            if self.config.get('lambda_func_form', 'linear') == 'linear':
                
                if loss_type == 'matching':
                    time_loss = self.compute_stabilized_matching_loss_linear(
                        intensity, event_times, lengths, T_obs
                    )
                else:
                    time_loss = self.compute_stabilized_mle_loss_linear(
                        intensity, event_times, lengths, T_obs
                    )
            elif self.config.get('lambda_func_form', 'linear') == 'exp':
                intensity = torch.clamp(intensity, min=self.epsilon)

                if loss_type == 'matching':
                    time_loss = self.compute_stabilized_matching_loss_exp(
                        intensity, event_times, lengths, T_obs
                    )
                else:
                    time_loss = self.compute_stabilized_mle_loss_exp(
                        intensity, event_times, lengths, T_obs
                    )

            type_loss = self.compute_type_loss(
                type_logits[:, :-1], event_types[:, 1:], self.model.type_embedding.weight, lengths
            )

            if self.config.get('lambda_func_form', 'linear') == 'linear':
                if loss_type == 'matching':
                    forecast_loss = self.compute_matching_forecasting_loss_linear(
                        intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                    )
                else:
                    forecast_loss = self.compute_mle_forecasting_loss_linear(
                        intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                ) 
            elif self.config.get('lambda_func_form', 'linear') == 'exp':
                if loss_type == 'matching':
                    forecast_loss = self.compute_matching_forecasting_loss_exp(
                        intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                    )
                else:
                    forecast_loss = self.compute_mle_forecasting_loss_exp(
                        intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                ) 
            
            forecast_weight = self.config.get('forecast_loss_weight', 1.0)
            type_weight = self.config.get('type_loss_weight', 1.0)
            vq_weight = self.config.get('vq_loss_weight', 1.0)
            combined_loss = time_loss + forecast_weight * forecast_loss + type_weight * type_loss + vq_weight * vq_loss
            # Check for NaN
            if torch.isnan(combined_loss) or torch.isinf(combined_loss):
                if torch.isnan(time_loss) or torch.isinf(time_loss):
                    self.logger.warning(f"NaN/Inf time loss detected in batch {num_batches}, skipping")
                if torch.isnan(type_loss) or torch.isinf(type_loss):
                    self.logger.warning(f"NaN/Inf type loss detected in batch {num_batches}, skipping")
                if torch.isnan(forecast_loss) or torch.isinf(forecast_loss):
                    self.logger.warning(f"NaN/Inf forecast loss detected in batch {num_batches}, skipping")
                if torch.isnan(vq_loss) or torch.isinf(vq_loss):
                    self.logger.warning(f"NaN/Inf VQ loss detected in batch {num_batches}, skipping")
                # self.logger.warning(f"NaN/Inf loss detected in batch {num_batches}, skipping")
                print("Losses:", time_loss.item(), type_loss.item(), forecast_loss.item(), vq_loss.item())
                num_batches += 1
                continue
            
            # Backward
            combined_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_time_loss += time_loss.item()
            total_type_loss += type_loss.item()
            total_forecast_loss += forecast_loss.item()
            total_vq_loss += vq_loss.item()
            total_combined_loss += combined_loss.item()
            num_batches += 1

            tqdm.set_postfix(pbar, {
                'train_loss': combined_loss.item(),
                'time_loss': time_loss.item(),
                'type_loss': type_loss.item(),
                'forecast_loss': forecast_loss.item(),
                'vq_loss': vq_loss.item()
            })
            
            # Log batch metrics
            if num_batches % 50 == 0:
                self.log_metrics('pretrain', 'all_domains', -1, num_batches, {
                    'train_loss': combined_loss.item(),
                    'time_loss': time_loss.item(),
                    'type_loss': type_loss.item(),
                    'forecast_loss': forecast_loss.item(),
                    'vq_loss': vq_loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })

        avg_time = total_time_loss / max(num_batches, 1)
        avg_type = total_type_loss / max(num_batches, 1)
        avg_forecast = total_forecast_loss / max(num_batches, 1)
        avg_vq = total_vq_loss / max(num_batches, 1)
        avg_total = total_combined_loss / max(num_batches, 1)

        return avg_time, avg_type, avg_forecast, avg_vq, avg_total

    
    def pretrain(self, num_epochs: int, batch_size: int, learning_rate: float, patience: int = 10, early_stopping_min_epochs: int = 10,
                  model_save_name:str = 'pretrained_foundation.pth', perform_early_stopping: bool = False):
        """Multi-domain pre-training with detailed tracking"""
        self.logger.info("\n" + "="*80)
        self.logger.info("PHASE 1: MULTI-DOMAIN PRE-TRAINING")
        self.logger.info("="*80)
        
        # self.model.unfreeze_all()
        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=learning_rate,
            weight_decay=self.config.get('weight_decay', 1e-4)
        )
        
        # self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        #     self.optimizer, T_0=10, T_mult=2
        # )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=num_epochs, eta_min=1e-6
        )
        
        best_loss = float('inf')
        best_dev_loss = float('inf')
        patience_counter = 0
        all_domains = list(self.loader.domains.keys())
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            time_loss, type_loss, forecast_loss, vq_loss, total_loss = self.pretrain_epoch(batch_size, self.config.get('mask_prob', 0.15))
            dev_metrics = self.evaluate(all_domains,'dev', batch_size)
            dev_time_loss = dev_metrics['surf_loss']
            dev_type_loss = dev_metrics['type_loss']
            dev_forecast_loss = dev_metrics['time_rmse']**2
            dev_vq_loss = dev_metrics.get('vq_loss', 0.0)
            dev_total_loss = dev_metrics['loss']
            
            self.scheduler.step()
            epoch_time = time.time() - epoch_start
            
            # Track history
            self.training_history['pretrain']['epochs'].append(epoch)
            self.training_history['pretrain']['time_loss'].append(time_loss)
            self.training_history['pretrain']['type_loss'].append(type_loss)
            self.training_history['pretrain']['forecast_loss'].append(forecast_loss)
            self.training_history['pretrain']['vq_loss'].append(vq_loss)
            self.training_history['pretrain']['total_loss'].append(total_loss)
            self.training_history['pretrain']['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            self.training_history['pretrain']['time_per_epoch'].append(epoch_time)
            self.training_history['pretrain']['dev_time_loss'].append(dev_time_loss)
            self.training_history['pretrain']['dev_type_loss'].append(dev_type_loss)
            self.training_history['pretrain']['dev_forecast_loss'].append(dev_forecast_loss)
            self.training_history['pretrain']['dev_vq_loss'].append(dev_vq_loss)
            self.training_history['pretrain']['dev_total_loss'].append(dev_total_loss)

            # Log metrics
            self.log_metrics('pretrain', 'all_domains', epoch, -1, {
                'train_loss': total_loss,
                'time_loss': time_loss,
                'type_loss': type_loss,
                'forecast_loss': forecast_loss,
                'vq_loss': vq_loss,
                'dev_loss': dev_total_loss,
                'dev_time_loss': dev_time_loss,
                'dev_type_loss': dev_type_loss,
                'dev_forecast_loss': dev_forecast_loss,
                'dev_vq_loss': dev_vq_loss,
                'learning_rate': self.optimizer.param_groups[0]['lr']
            })

            # Save best
            if dev_total_loss < best_dev_loss:
                best_dev_loss = dev_total_loss
                patience_counter = 0
                torch.save(self.model.state_dict(),
                        os.path.join(self.results_dir, model_save_name))
                self.logger.info(f"  → Epoch {epoch}: New best (dev loss: {best_dev_loss:.6f})")
            else:
                if epoch >= early_stopping_min_epochs:
                    patience_counter += 1
            
            # if total_loss < best_loss:
            #     best_loss = total_loss
            #     torch.save(self.model.state_dict(),
            #               os.path.join(self.results_dir, model_save_name))
            #     self.logger.info(f"  → Epoch {epoch}: New best (train loss: {best_loss:.6f})")
            
            # if epoch % 5 == 0:
            self.logger.info(
                f"Train Metrics - Epoch {epoch:3d}/{num_epochs} | "
                f"Time: {time_loss:.6f} | Type: {type_loss:.6f} | Forecast: {forecast_loss:.6f} | VQ: {vq_loss:.6f} | "
                f"Total: {total_loss:.6f} | Time: {epoch_time:.2f}s | "
                f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
            )
            self.logger.info(
                f" Dev Metrics - Epoch {epoch:3d}/{num_epochs} | "
                f"Time: {dev_time_loss:.6f} | Type: {dev_type_loss:.6f} | Forecast: {dev_forecast_loss:.6f} | VQ: {dev_vq_loss:.6f} | "
                f"Total: {dev_total_loss:.6f}"
            )

            if patience_counter >= patience and epoch >= early_stopping_min_epochs and perform_early_stopping:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        self.logger.info(f"\nPre-training completed. Best dev loss: {best_dev_loss:.6f}")
        
        # Save history
        with open(os.path.join(self.results_dir, 'pretrain_history.json'), 'w') as f:
            json.dump(self.training_history['pretrain'], f, indent=2)
        
        return self.training_history['pretrain']


    def finetune_epoch(self, domain_name: str, batch_size: int):
        """Fine-tuning epoch"""

        self.model.train()
        
        domain_data = self.loader.get_domain_data(domain_name, 'train')
        indices = np.random.permutation(len(domain_data))
        
        total_combined_loss = 0.0
        total_time_loss = 0.0
        total_type_loss = 0.0
        total_forecast_loss = 0.0
        total_vq_loss = 0.0
        num_batches = 0
        
        loss_type = self.config.get('loss_type', 'mle')

        # create causal mask
        causal_mask = torch.triu(torch.ones((self.loader.max_seq_length +1, self.loader.max_seq_length +1), device=self.device), diagonal=1).bool()
        
        pbar = tqdm(range(0, len(domain_data), batch_size), desc="Finetuning Batches") 
        for i in pbar:
            batch_indices = indices[i:i+batch_size]
            
            batch_data = self.loader.get_batch(domain_data, batch_indices, self.device)
            
            if batch_data is None:
                continue
            
            event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, eos_mask_positions = batch_data
            
            self.optimizer.zero_grad(set_to_none=True)
            
            # Forward
            type_logits, intensity, vq_loss = self.model(
                event_times.unsqueeze(-1), inter_event_times.unsqueeze(-1), event_types, causal_mask, eos_mask_positions
            )

            intensity = intensity.squeeze(-1).clamp(min=self.epsilon)
            
            # Compute loss
            if self.config.get('lambda_func_form', 'linear') == 'linear':
                # Compute losses
                if loss_type == 'matching':
                    time_loss = self.compute_stabilized_matching_loss_linear(
                        intensity, event_times, lengths, T_obs
                    )
                else:
                    time_loss = self.compute_stabilized_mle_loss_linear(
                        intensity, event_times, lengths, T_obs
                    )
            elif self.config.get('lambda_func_form', 'linear') == 'exp':
                # Compute losses
                if loss_type == 'matching':
                    time_loss = self.compute_stabilized_mle_loss_exp(
                        intensity, event_times, lengths, T_obs
                    )
                else:
                    time_loss = self.compute_stabilized_mle_loss_exp(
                        intensity, event_times, lengths, T_obs
                    )

            type_loss = self.compute_type_loss(
                type_logits[:, :-1], event_types[:, 1:], self.model.type_embedding.weight, lengths
            )

            if self.config.get('lambda_func_form', 'linear') == 'linear':
                if loss_type == 'matching':
                    forecast_loss = self.compute_matching_forecasting_loss_linear(
                        intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                    )
                else:
                    forecast_loss = self.compute_mle_forecasting_loss_linear(
                        intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                ) 
            elif self.config.get('lambda_func_form', 'linear') == 'exp':
                forecast_loss = self.compute_mle_forecasting_loss_exp(
                    intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                )
            
            forecast_weight = self.config.get('forecast_loss_weight', 1.0)
            type_weight = self.config.get('type_loss_weight', 1.0)
            vq_weight = self.config.get('vq_loss_weight', 1.0)
                
            combined_loss = time_loss + forecast_weight * forecast_loss + type_weight * type_loss + vq_weight * vq_loss

            if torch.isnan(combined_loss) or torch.isinf(combined_loss):
                self.logger.warning(f"NaN/Inf loss in fine-tuning batch {num_batches}, skipping")
                continue
            
            # Backward
            combined_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_combined_loss += combined_loss.item()
            total_time_loss += time_loss.item()
            total_type_loss += type_loss.item()
            total_forecast_loss += forecast_loss.item()
            total_vq_loss += vq_loss.item()
            num_batches += 1

            tqdm.set_postfix(pbar, {
                'train_loss': combined_loss.item(),
                'time_loss': time_loss.item(),
                'type_loss': type_loss.item(),
                'forecast_loss': forecast_loss.item(),
                'vq_loss': vq_loss.item()
            })
            
            # Log batch metrics
            if num_batches % 20 == 0:
                self.log_metrics('finetune', domain_name, -1, num_batches, {
                    'train_loss': combined_loss.item(),
                    'time_loss': time_loss.item(),
                    'type_loss': type_loss.item(),
                    'forecast_loss': forecast_loss.item(),
                    'vq_loss': vq_loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })

        avg_time = total_time_loss / max(num_batches, 1)
        avg_type = total_type_loss / max(num_batches, 1)
        avg_forecast = total_forecast_loss / max(num_batches, 1)
        avg_vq = total_vq_loss / max(num_batches, 1)
        avg_total = total_combined_loss / max(num_batches, 1)

        return avg_total


    def finetune_on_domain(self, domain_name: str, num_epochs: int, batch_size: int,
                          learning_rate: float, patience: int = 10):
        """Fine-tune with comprehensive tracking"""
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"PHASE 2: FINE-TUNING ON {domain_name.upper()}")
        self.logger.info(f"{'='*80}")
        
        # Load pre-trained
        pretrain_path = os.path.join(self.results_dir, 'pretrained_foundation.pth')
        if os.path.exists(pretrain_path):
            self.model.load_state_dict(torch.load(pretrain_path, map_location=self.device))
            self.logger.info("✓ Loaded pre-trained foundation model")
        
        
        self.model.unfreeze_all()
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"✓ Training all parameters: {trainable:,}")
        
        # Optimizer
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.AdamW(trainable_params, lr=learning_rate,
                                    weight_decay=self.config.get('weight_decay', 1e-4))
        
        # self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=5, T_mult=2)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=num_epochs, eta_min=1e-6
        )
        # Initialize domain history
        self.training_history['finetune'][domain_name] = {
            'epochs': [],
            'train_loss': [],
            'dev_loss': [],
            'dev_accuracy': [],
            'dev_time_rmse': [],
            'learning_rate': [],
            'time_per_epoch': []
        }
        
        best_dev_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            train_loss = self.finetune_epoch(domain_name, batch_size)
            self.scheduler.step()
            
            # Evaluate
            dev_metrics = self.evaluate([domain_name], 'dev', batch_size)
            epoch_time = time.time() - epoch_start
            
            # Track
            hist = self.training_history['finetune'][domain_name]
            hist['epochs'].append(epoch)
            hist['train_loss'].append(train_loss)
            hist['dev_loss'].append(dev_metrics['loss'])
            hist['dev_accuracy'].append(dev_metrics['type_accuracy'])
            hist['dev_time_rmse'].append(dev_metrics['time_rmse'])
            hist['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            hist['time_per_epoch'].append(epoch_time)
            
            # Log
            self.log_metrics('finetune', domain_name, epoch, -1, {
                'train_loss': train_loss,
                'dev_loss': dev_metrics['loss'],
                'dev_accuracy': dev_metrics['type_accuracy'],
                'time_rmse': dev_metrics['time_rmse'],
                'learning_rate': self.optimizer.param_groups[0]['lr']
            })
            
            # Save best
            if dev_metrics['loss'] < best_dev_loss:
                best_dev_loss = dev_metrics['loss']
                patience_counter = 0
                torch.save(self.model.state_dict(),
                          os.path.join(self.results_dir, f'finetuned_{domain_name}.pth'))
                self.logger.info(f"  → Epoch {epoch}: New best (dev loss: {best_dev_loss:.6f})")
            else:
                patience_counter += 1
            
            if epoch % 5 == 0 or epoch == num_epochs - 1:
                self.logger.info(
                    f"Epoch {epoch:3d}/{num_epochs} | Train: {train_loss:.6f} | "
                    f"Dev: {dev_metrics['loss']:.6f} | Acc: {dev_metrics['type_accuracy']:.4f} | "
                    f"RMSE: {dev_metrics['time_rmse']:.4f} | Time: {epoch_time:.2f}s"
                )
            
            if patience_counter >= patience:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        self.logger.info(f"\nFine-tuning completed. Best dev loss: {best_dev_loss:.6f}")
        
        return self.training_history['finetune'][domain_name]


    def log_metrics(self, phase: str, domain: str, epoch: int, batch: int, metrics: dict):
        """Log metrics to CSV"""
        with open(self.metrics_log, 'a') as f:
            f.write(f"{phase},{domain},{epoch},{batch},"
                   f"{metrics.get('train_loss', 'N/A')},"
                   f"{metrics.get('time_loss', 'N/A')},"
                   f"{metrics.get('type_loss', 'N/A')},"
                   f"{metrics.get('forecast_loss', 'N/A')},"
                   f"{metrics.get('vq_loss', 'N/A')},"
                   f"{metrics.get('dev_loss', 'N/A')},"
                   f"{metrics.get('dev_accuracy', 'N/A')},"
                   f"{metrics.get('time_rmse', 'N/A')},"
                   f"{metrics.get('type_accuracy', 'N/A')},"
                   f"{metrics.get('learning_rate', 'N/A')}\n")

    def evaluate(self, domains: List[str], split: str = 'test', batch_size: int = 32):
        """Comprehensive evaluation"""

        self.model.eval()

        all_data = []
        
        for domain_name in domains:
            domain_data = self.loader.get_domain_data(domain_name, split)
            all_data.extend(domain_data)
        
        time_losses = []
        type_accuracies = []
        type_losses = []
        forecast_losses = []
        vq_losses = []
        mae_losses = []

        num_time_losses = []
        num_type_losses = []
        num_type_accuracies = []
        num_forecast_losses = []
        num_vq_losses = []
        num_batches = 0
        
        loss_type = self.config.get('loss_type', 'mle')

        causal_mask = torch.triu(torch.ones((self.loader.max_seq_length +1, self.loader.max_seq_length +1), device=self.device), diagonal=1).bool()
        
        with torch.no_grad():
            pbar = tqdm(range(0, len(all_data), batch_size), desc="Eval Batches") 
            for i in pbar:
                batch_indices = list(range(i, min(i + batch_size, len(all_data))))
                
                batch_data = self.loader.get_batch(all_data, batch_indices, self.device)
                
                if batch_data is None:
                    continue
                
                event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, eos_mask_positions = batch_data
                # event_times, event_types, lengths, T_obs, domain_ids = batch_data
                

                type_logits, intensity, vq_loss = self.model(
                event_times.unsqueeze(-1), inter_event_times.unsqueeze(-1), event_types, causal_mask, eos_mask_positions
                )

                intensity = intensity.squeeze(-1).clamp(min=self.epsilon)

                # Compute loss
                if self.config.get('lambda_func_form', 'linear') == 'linear':
                    # Compute losses
                    if loss_type == 'matching':
                        time_loss, num_time_events = self.compute_stabilized_matching_loss_linear(
                            intensity, event_times, lengths, T_obs, return_num_points=True
                        )
                    else:
                        time_loss, num_time_events = self.compute_stabilized_mle_loss_linear(
                            intensity, event_times, lengths, T_obs, return_num_points=True
                        )
                elif self.config.get('lambda_func_form', 'linear') == 'exp':
                    # Compute losses
                    if loss_type == 'matching':
                        time_loss, num_time_events = self.compute_stabilized_mle_loss_exp(
                            intensity, event_times, lengths, T_obs, return_num_points=True
                        )
                    else:
                        time_loss, num_time_events = self.compute_stabilized_mle_loss_exp(
                            intensity, event_times, lengths, T_obs, return_num_points=True
                        )

                type_loss, type_accuracy, num_type_events = self.compute_type_loss(
                    type_logits[:, :-1], event_types[:, 1:], self.model.type_embedding.weight, lengths, return_type_accuracy=True, return_num_points=True
                )

                if self.config.get('lambda_func_form', 'linear') == 'linear':
                    if loss_type == 'matching':
                        forecast_loss, mae_loss, num_forecast_events = self.compute_matching_forecasting_loss_linear(
                            intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float(), return_num_points=True, return_mae=True
                        )
                    else:
                        forecast_loss, mae_loss, num_forecast_events = self.compute_mle_forecasting_loss_linear(
                            intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float(), return_num_points=True, return_mae=True
                        )
                elif self.config.get('lambda_func_form', 'linear') == 'exp':
                    forecast_loss, mae_loss, num_forecast_events = self.compute_mle_forecasting_loss_exp(
                            intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float(), return_num_points=True, return_mae=True
                        )

                total_loss = time_loss + self.config.get("forecast_loss_weight", 1.0) * forecast_loss + self.config.get("type_loss_weight", 1.0) * type_loss + self.config.get("vq_loss_weight", 1.0) * vq_loss
                

                forecast_losses.append(forecast_loss.item() * num_forecast_events)
                vq_losses.append(vq_loss.item() * num_forecast_events)
                type_accuracies.append(type_accuracy.item() * num_type_events)
                time_losses.append(time_loss.item() * num_time_events)
                mae_losses.append(mae_loss.item() * num_forecast_events)
                type_losses.append(type_loss.item() * num_type_events)

                num_time_losses.append(num_time_events)
                num_type_accuracies.append(num_type_events)
                num_forecast_losses.append(num_forecast_events)
                num_vq_losses.append(num_forecast_events)
                num_type_losses.append(num_type_events)
                num_batches += 1
                
                tqdm.set_postfix(pbar, {
                    'dev_total_loss': total_loss.item(),
                    'dev_time_loss': time_loss.item(),
                    'dev_type_loss': type_loss.item(),
                    'dev_forecast_loss': forecast_loss.item(),
                    'dev_vq_loss': vq_loss.item(),
                    'dev_mae_loss': mae_loss.item(),
                })
        
        # avg_loss = np.mean(total_losses) if total_losses else 0.0
        # avg_time_loss = np.mean(time_losses) if time_losses else 0.0
        # avg_type_accuracy = np.mean(type_accuracies) if type_accuracies else 0.0
        # avg_forecast_loss = np.mean(forecast_losses) if forecast_losses else 0.0
        avg_time_loss = np.sum(time_losses) / max(np.sum(num_time_losses), 1)
        avg_type_loss = np.sum(type_losses) / max(np.sum(num_type_losses), 1)
        avg_type_accuracy = np.sum(type_accuracies) / max(np.sum(num_type_accuracies), 1)
        avg_vq_loss = np.sum(vq_losses) / max(np.sum(num_vq_losses), 1)
        avg_rmse = np.sqrt(np.sum(forecast_losses) / max(np.sum(num_forecast_losses), 1))
        avg_mae_loss = np.sum(mae_losses) / max(np.sum(num_forecast_losses), 1)
        avg_loss = avg_time_loss + self.config.get("forecast_loss_weight", 1.0) * avg_rmse ** 2 + self.config.get("type_loss_weight", 1.0) * avg_type_loss + self.config.get("vq_loss_weight", 1.0) * avg_vq_loss
        return {
            'loss': avg_loss,
            'surf_loss': avg_time_loss,
            'type_loss': avg_type_loss,
            'vq_loss': avg_vq_loss,
            'time_rmse': avg_rmse,
            'time_mae': avg_mae_loss,
            'type_accuracy': avg_type_accuracy,
            'num_predictions': len(all_data)
        }
    