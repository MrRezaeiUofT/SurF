from trainer import SurFTrainer
from fewshot_model import FewShotSurFModel
from fewshot_data import FewShotTPPDataLoader
from tqdm import tqdm
import torch
import numpy as np
import torch.optim as optim
import time
import os
import json
from typing import List, Dict

class FewShotSurFTrainer(SurFTrainer):
    def __init__(self, model: FewShotSurFModel, loader: FewShotTPPDataLoader, device: str, config: dict):
        super().__init__(model, loader, device, config)

        self.training_history['pretrain'] = {
            'pretrain_time_loss': [],
            'pretrain_forecast_loss': [],
            'pretrain_total_loss': [],
            'fewshot_time_loss': [],
            'fewshot_forecast_loss': [],
            'fewshot_total_loss': [],
            'epochs': [],
            'learning_rate': [],
            'time_per_epoch': [],
            'dev_pretrain_time_loss': [],
            'dev_pretrain_forecast_loss': [],
            'dev_pretrain_total_loss': [],
            'dev_fewshot_time_loss': [],
            'dev_fewshot_forecast_loss': [],
            'dev_fewshot_total_loss': []
        }

    
    def pretrain_epoch(self, batch_size, mask_prob = 0.15):
        self.model.train()
        
        combined_data = self.loader.get_combined_data('train')
        indices = np.random.permutation(len(combined_data))

        combined_data_fewshot, domain_wise_sequences = self.loader.get_combined_data_fewshot('train', return_domain_wise=True)
        indices_fewshot = np.random.permutation(len(combined_data_fewshot))
        
        total_pretrain_time_loss = 0.0
        total_pretrain_forecast_loss = 0.0
        total_combined_pretrain_loss = 0.0

        total_fewshot_time_loss = 0.0
        total_fewshot_forecast_loss = 0.0
        total_combined_fewshot_loss = 0.0
        
        num_batches = 0
        
        loss_type = self.config.get('loss_type', 'mle')

        pbar = tqdm(range(0, max(len(combined_data), len(combined_data_fewshot)), batch_size), desc="Pre-training Batches") 
        for i in pbar:

            # first, a normal masked batch
            if (i % len(combined_data)) + batch_size > len(combined_data):
                batch_indices = indices[i % len(combined_data): len(combined_data)]
            else:
                batch_indices = indices[i % len(combined_data): (i % len(combined_data)) + batch_size]
        
            batch_data = self.loader.create_masked_batch(
                combined_data, batch_indices, self.device, mask_prob
            )

            # print(f"Allocated after data pretrain: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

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
            
            causal_mask = torch.triu(torch.ones((event_times.size(1), event_times.size(1)), device=self.device), diagonal=1)

            self.optimizer.zero_grad(set_to_none=True)
            
            # Forward
            intensity = self.model(
                event_times.unsqueeze(-1), inter_event_times.unsqueeze(-1), causal_mask_encoder=causal_mask, src_key_padding_mask_encoder=src_key_padding_mask
            )

            # print(f"Allocated after model pretrain: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

            
            intensity = intensity.clamp(min=self.epsilon).squeeze(-1)

            if self.config.get('lambda_func_form', 'linear') == 'linear':
                
                if loss_type == 'matching':
                    pretrain_time_loss = self.compute_stabilized_matching_loss_linear(
                        intensity, event_times, lengths, T_obs
                    )
                    pretrain_forecast_loss = self.compute_matching_forecasting_loss_linear(
                        intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                    )
                else:
                    pretrain_time_loss = self.compute_stabilized_mle_loss_linear(
                        intensity, event_times, lengths, T_obs
                    )
                    pretrain_forecast_loss = self.compute_mle_forecasting_loss_linear(
                        intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                    ) 
            elif self.config.get('lambda_func_form', 'linear') == 'exp':
                intensity = torch.clamp(intensity, min=self.epsilon)

                if loss_type == 'matching':
                    pretrain_time_loss = self.compute_stabilized_matching_loss_exp(
                        intensity, event_times, lengths, T_obs
                    )
                    pretrain_forecast_loss = self.compute_matching_forecasting_loss_exp(
                        intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                    )
                else:
                    pretrain_time_loss = self.compute_stabilized_mle_loss_exp(
                        intensity, event_times, lengths, T_obs
                    )
                    pretrain_forecast_loss = self.compute_mle_forecasting_loss_exp(
                        intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                    ) 


            forecast_weight_pretrain = self.config.get('pretrain_forecast_loss_weight', 1.0)
            
            combined_pretrain_loss = pretrain_time_loss + forecast_weight_pretrain * pretrain_forecast_loss
            # print(f"Allocated after losses pretrain: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
            # Check for NaN
            if torch.isnan(combined_pretrain_loss) or torch.isinf(combined_pretrain_loss):
                if torch.isnan(pretrain_time_loss) or torch.isinf(pretrain_time_loss):
                    self.logger.warning(f"NaN/Inf time loss detected in batch {num_batches}, skipping")
                    self.logger.warning(f"NaN/Inf type loss detected in batch {num_batches}, skipping")
                if torch.isnan(pretrain_forecast_loss) or torch.isinf(pretrain_forecast_loss):
                    self.logger.warning(f"NaN/Inf forecast loss detected in batch {num_batches}, skipping")
                # self.logger.warning(f"NaN/Inf loss detected in batch {num_batches}, skipping")
                print("Losses:", pretrain_time_loss.item(), pretrain_forecast_loss.item())
                num_batches += 1
                del combined_pretrain_loss, pretrain_time_loss, pretrain_forecast_loss, intensity
                torch.cuda.empty_cache()
                continue
            
            combined_pretrain_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_pretrain_time_loss += pretrain_time_loss.item()
            total_pretrain_forecast_loss += pretrain_forecast_loss.item()
            total_combined_pretrain_loss += combined_pretrain_loss.item()
            num_batches += 1

            tqdm.set_postfix(pbar, {
                'train_loss': combined_pretrain_loss.item(),
                'time_loss': pretrain_time_loss.item(),
                'forecast_loss': pretrain_forecast_loss.item(),
            })

            ############################################### FEW SHOT PART #####################################################
            self.optimizer.zero_grad(set_to_none=True)

            if (i % len(combined_data_fewshot)) + batch_size > len(combined_data_fewshot):
                batch_indices_fewshot = indices_fewshot[i % len(combined_data_fewshot): len(combined_data_fewshot)]
            else:
                batch_indices_fewshot = indices_fewshot[i % len(combined_data_fewshot):(i % len(combined_data_fewshot)) + batch_size]

            batch_data_fewshot = self.loader.create_masked_fewshot_batch(
                combined_data_fewshot, domain_wise_sequences, batch_indices_fewshot,  self.device, mask_prob, batch_size=batch_size
            )
            if batch_data_fewshot is None:
                continue
            # get the data from the dictionary of batch_data
            query_event_times = batch_data_fewshot['query_event_times']
            query_inter_event_times = batch_data_fewshot['query_inter_event_times']
            query_lengths = batch_data_fewshot['query_lengths']
            query_T_obs = batch_data_fewshot['query_T_obs']
            query_domain_ids = batch_data_fewshot['query_domain_ids']
            query_decoder_mask_positions = batch_data_fewshot['query_decoder_mask_positions']
            query_decoder_eos_mask_positions = batch_data_fewshot['query_decoder_eos_mask_positions']
            query_decoder_causal_mask = batch_data_fewshot['query_decoder_causal_mask']

            support_event_times = batch_data_fewshot['support_event_times']
            support_inter_event_times = batch_data_fewshot['support_inter_event_times']
            support_lengths = batch_data_fewshot['support_lengths']
            support_T_obs = batch_data_fewshot['support_T_obs']
            support_domain_ids = batch_data_fewshot['support_domain_ids']
            support_encoder_eos_mask_positions = batch_data_fewshot['support_encoder_eos_mask_positions']
            support_encoder_causal_mask = batch_data_fewshot['support_encoder_causal_mask']
            support_decoder_mask_positions = batch_data_fewshot['support_decoder_mask_positions']
            support_size = batch_data_fewshot['support_size']

            # print(f"Allocated after data fewshot: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")


            if query_decoder_mask_positions is None and query_decoder_eos_mask_positions is None:
                query_decoder_src_key_padding_mask = None
            elif query_decoder_mask_positions is not None and query_decoder_eos_mask_positions is None:
                query_decoder_src_key_padding_mask = query_decoder_mask_positions
            elif query_decoder_mask_positions is None and query_decoder_eos_mask_positions is not None:
                query_decoder_src_key_padding_mask = query_decoder_eos_mask_positions
            else:
                query_decoder_src_key_padding_mask = query_decoder_mask_positions * query_decoder_eos_mask_positions
            
            # Forward
            fewshot_intensity = self.model(
                query_event_times.unsqueeze(-1), query_inter_event_times.unsqueeze(-1),
                support_event_times.unsqueeze(-1), support_inter_event_times.unsqueeze(-1),
                causal_mask_decoder=query_decoder_causal_mask,
                src_key_padding_mask_decoder=query_decoder_src_key_padding_mask,
                causal_mask_encoder=support_encoder_causal_mask,
                src_key_padding_mask_encoder=support_encoder_eos_mask_positions,
                src_key_padding_mask_memory=support_decoder_mask_positions,
                support_size=support_size
            )

            # print(f"Allocated after model fewshot: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

            fewshot_intensity = fewshot_intensity.clamp(min=self.epsilon).squeeze(-1)

            if self.config.get('lambda_func_form', 'linear') == 'linear':
                if loss_type == 'matching':
                    
                    fewshot_time_loss = self.compute_stabilized_matching_loss_linear(
                        fewshot_intensity, query_event_times, query_lengths, query_T_obs
                    ) 
                else:
                    # print("shapes")
                    # print("Fewshot intensity:", fewshot_intensity.shape)
                    # print("Query event times:", query_event_times.shape)
                    # print("Query lengths:", query_lengths.shape)
                    fewshot_time_loss = self.compute_stabilized_mle_loss_linear(
                        fewshot_intensity, query_event_times, query_lengths, query_T_obs
            
                    )

                fewshot_forecast_loss = self.compute_mle_forecasting_loss_linear(
                    fewshot_intensity[:, :-1], query_event_times[:, 1:], (1 - query_decoder_eos_mask_positions[:, 1:]).float()
                )
            elif self.config.get('lambda_func_form', 'linear') == 'exp':
                fewshot_intensity = torch.clamp(fewshot_intensity, min=self.epsilon)

                if loss_type == 'matching':
                    fewshot_time_loss = self.compute_stabilized_matching_loss_exp(
                        fewshot_intensity, query_event_times, query_lengths, query_T_obs
                    ) 
                else:
                    fewshot_time_loss = self.compute_stabilized_mle_loss_exp(
                        fewshot_intensity, query_event_times, query_lengths, query_T_obs
                    )

                fewshot_forecast_loss = self.compute_mle_forecasting_loss_exp(
                    fewshot_intensity[:, :-1], query_event_times[:, 1:], (1 - query_decoder_eos_mask_positions[:, 1:]).float()
                )

            # print(f"Allocated after losses fewshot: {torch.cuda.memory_allocated() / 1024**3:.2f} GB") 
            
            forecast_weight_fewshot = self.config.get('fewshot_forecast_loss_weight', 1.0)
            combined_fewshot_loss = fewshot_time_loss + forecast_weight_fewshot * fewshot_forecast_loss
            # Check for NaN

            if torch.isnan(combined_fewshot_loss) or torch.isinf(combined_fewshot_loss):
                if torch.isnan(fewshot_time_loss) or torch.isinf(fewshot_time_loss):
                    self.logger.warning(f"NaN/Inf fewshot time loss detected in batch {num_batches}, skipping")
                if torch.isnan(fewshot_forecast_loss) or torch.isinf(fewshot_forecast_loss):
                    self.logger.warning(f"NaN/Inf fewshot forecast loss detected in batch {num_batches}, skipping")
                num_batches += 1
                del combined_fewshot_loss, fewshot_time_loss, fewshot_forecast_loss, fewshot_intensity
                torch.cuda.empty_cache()
                continue
            
            combined_fewshot_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_fewshot_time_loss += fewshot_time_loss.item()
            total_fewshot_forecast_loss += fewshot_forecast_loss.item()
            total_combined_fewshot_loss += combined_fewshot_loss.item()
            num_batches += 1

            tqdm.set_postfix(pbar, {
                'fewshot_train_loss': combined_fewshot_loss.item(),
                'fewshot_time_loss': fewshot_time_loss.item(),
                'fewshot_forecast_loss': fewshot_forecast_loss.item(),
            })

            if num_batches % 50 == 0:
                self.log_metrics('fewshot_pretrain', 'all_domains', -1, num_batches, {
                    'fewshot_train_loss': combined_fewshot_loss.item(),
                    'fewshot_time_loss': fewshot_time_loss.item(),
                    'fewshot_forecast_loss': fewshot_forecast_loss.item(),
                    'pretrain_train_loss': combined_pretrain_loss.item(),
                    'pretrain_time_loss': pretrain_time_loss.item(),
                    'pretrain_forecast_loss': pretrain_forecast_loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })  

        avg_time_fewshot = total_fewshot_time_loss / max(num_batches, 1)
        avg_forecast_fewshot = total_fewshot_forecast_loss / max(num_batches, 1)      
        avg_total_fewshot = total_combined_fewshot_loss / max(num_batches, 1)
        avg_time_pretrain = total_pretrain_time_loss / max(num_batches, 1)
        avg_forecast_pretrain = total_pretrain_forecast_loss / max(num_batches, 1)
        avg_total_pretrain = total_combined_pretrain_loss / max(num_batches, 1)

            # Backward
                    

        return avg_time_pretrain, avg_forecast_pretrain, avg_total_pretrain, avg_time_fewshot, avg_forecast_fewshot, avg_total_fewshot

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
            
            pretrain_time_loss, pretrain_forecast_loss, pretrain_total_loss, fewshot_time_loss, fewshot_forecast_loss, fewshot_total_loss = self.pretrain_epoch(batch_size, self.config.get('mask_prob', 0.15))

            dev_pretrain_metrics = self.evaluate(all_domains,'dev', batch_size)
            dev_pretrain_time_loss = dev_pretrain_metrics['surf_loss']
            dev_pretrain_forecast_loss = dev_pretrain_metrics['time_rmse']**2
            dev_pretrain_total_loss = dev_pretrain_metrics['loss']

            dev_fewshot_metrics = self.evaluate_fewshot(all_domains,'dev', batch_size)
            dev_fewshot_time_loss = dev_fewshot_metrics['fewshot_surf_loss']
            dev_fewshot_forecast_loss = dev_fewshot_metrics['fewshot_time_rmse']**2
            dev_fewshot_total_loss = dev_fewshot_metrics['fewshot_loss']


            
            self.scheduler.step()
            epoch_time = time.time() - epoch_start
            
            # Track history
            self.training_history['pretrain']['epochs'].append(epoch)
            self.training_history['pretrain']['pretrain_time_loss'].append(pretrain_time_loss)
            self.training_history['pretrain']['pretrain_forecast_loss'].append(pretrain_forecast_loss)
            self.training_history['pretrain']['pretrain_total_loss'].append(pretrain_total_loss)
            self.training_history['pretrain']['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            self.training_history['pretrain']['time_per_epoch'].append(epoch_time)
            self.training_history['pretrain']['dev_pretrain_time_loss'].append(dev_pretrain_time_loss)
            self.training_history['pretrain']['dev_pretrain_forecast_loss'].append(dev_pretrain_forecast_loss)
            self.training_history['pretrain']['dev_pretrain_total_loss'].append(dev_pretrain_total_loss)

            self.training_history['pretrain']['fewshot_time_loss'].append(fewshot_time_loss)
            self.training_history['pretrain']['fewshot_forecast_loss'].append(fewshot_forecast_loss)
            self.training_history['pretrain']['fewshot_total_loss'].append(fewshot_total_loss)
            self.training_history['pretrain']['dev_fewshot_time_loss'].append(dev_fewshot_time_loss)
            self.training_history['pretrain']['dev_fewshot_forecast_loss'].append(dev_fewshot_forecast_loss)
            self.training_history['pretrain']['dev_fewshot_total_loss'].append(dev_fewshot_total_loss)

            # Log metrics
            self.log_metrics('pretrain', 'all_domains', epoch, -1, {
                'pretrain_train_loss': pretrain_total_loss,
                'pretrain_time_loss': pretrain_time_loss,
                'pretrain_forecast_loss': pretrain_forecast_loss,
                'pretrain_dev_loss': dev_pretrain_total_loss,
                'pretrain_dev_time_loss': dev_pretrain_time_loss,
                'pretrain_dev_forecast_loss': dev_pretrain_forecast_loss,
                'fewshot_train_loss': fewshot_total_loss,
                'fewshot_time_loss': fewshot_time_loss,
                'fewshot_forecast_loss': fewshot_forecast_loss,
                'fewshot_dev_loss': dev_fewshot_total_loss,
                'fewshot_dev_time_loss': dev_fewshot_time_loss,
                'fewshot_dev_forecast_loss': dev_fewshot_forecast_loss,
                'learning_rate': self.optimizer.param_groups[0]['lr']
            })

            dev_total_loss = dev_pretrain_total_loss + dev_fewshot_total_loss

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
                f"Pretrain Time: {pretrain_time_loss:.6f} | Pretrain Forecast: {pretrain_forecast_loss:.6f} | "
                f"Pretrain Total: {pretrain_total_loss:.6f} | Fewshot Time: {fewshot_time_loss:.6f} | Fewshot Forecast: {fewshot_forecast_loss:.6f} | Fewshot Total: {fewshot_total_loss:.6f} | "
                f"Time: {epoch_time:.2f}s LR: {self.optimizer.param_groups[0]['lr']:.2e}"
            )
            self.logger.info(
                f" Dev Metrics - Epoch {epoch:3d}/{num_epochs} | "
                f"Pretrain Time: {dev_pretrain_time_loss:.6f} | Pretrain Forecast: {dev_pretrain_forecast_loss:.6f} | "
                f"Pretrain Total: {dev_pretrain_total_loss:.6f} | Fewshot Time: {dev_fewshot_time_loss:.6f} | Fewshot Forecast: {dev_fewshot_forecast_loss:.6f} | Fewshot Total: {dev_fewshot_total_loss:.6f}"
            )

            if patience_counter >= patience and epoch >= early_stopping_min_epochs and perform_early_stopping:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        self.logger.info(f"\nPre-training completed. Best dev loss: {best_dev_loss:.6f}")
        
        # Save history
        with open(os.path.join(self.results_dir, 'pretrain_history.json'), 'w') as f:
            json.dump(self.training_history['pretrain'], f, indent=2)
        
        return self.training_history['pretrain']
    
    # same as SurFTrainer.evaluate but without type loss
    def evaluate(self, domains: List[str], split: str = 'test', batch_size: int = 32):
        """Comprehensive evaluation"""

        self.model.eval()

        all_data = []
        
        for domain_name in domains:
            domain_data = self.loader.get_domain_data(domain_name, split)
            all_data.extend(domain_data)
        
        time_losses = []
        forecast_losses = []
        mae_losses = []

        num_time_losses = []
        num_forecast_losses = []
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
                

                intensity = self.model(
                event_times.unsqueeze(-1), inter_event_times.unsqueeze(-1), causal_mask_encoder=causal_mask, src_key_padding_mask_encoder=eos_mask_positions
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

                total_loss = time_loss + self.config.get("pretrain_forecast_loss_weight", 1.0) * forecast_loss

                forecast_losses.append(forecast_loss.item() * num_forecast_events)
                time_losses.append(time_loss.item() * num_time_events)
                mae_losses.append(mae_loss.item() * num_forecast_events)

                num_time_losses.append(num_time_events)
                num_forecast_losses.append(num_forecast_events)
                num_batches += 1
                
                tqdm.set_postfix(pbar, {
                    'dev_total_loss': total_loss.item(),
                    'dev_time_loss': time_loss.item(),
                    'dev_forecast_loss': forecast_loss.item(),
                    'dev_mae_loss': mae_loss.item(),
                })
        
        # avg_loss = np.mean(total_losses) if total_losses else 0.0
        # avg_time_loss = np.mean(time_losses) if time_losses else 0.0
        # avg_type_accuracy = np.mean(type_accuracies) if type_accuracies else 0.0
        # avg_forecast_loss = np.mean(forecast_losses) if forecast_losses else 0.0
        avg_time_loss = np.sum(time_losses) / max(np.sum(num_time_losses), 1)
        avg_rmse = np.sqrt(np.sum(forecast_losses) / max(np.sum(num_forecast_losses), 1))
        avg_mae_loss = np.sum(mae_losses) / max(np.sum(num_forecast_losses), 1)
        avg_loss = avg_time_loss + self.config.get("pretrain_forecast_loss_weight", 1.0) * avg_rmse ** 2
        return {
            'loss': avg_loss,
            'surf_loss': avg_time_loss,
            'time_rmse': avg_rmse,
            'time_mae': avg_mae_loss,
            'num_predictions': len(all_data)
        }

    def evaluate_fewshot(self, domains: List[str], split: str = 'test', batch_size: int = 32):
        """Comprehensive evaluation for few-shot setting"""

        self.model.eval()

        all_data, domain_wise_sequences = self.loader.get_combined_data_fewshot(split, return_domain_wise=True, domains=domains)
        
        time_losses = []
        forecast_losses = []
        mae_losses = []

        num_time_losses = []
        num_forecast_losses = []
        num_batches = 0
        
        loss_type = self.config.get('loss_type', 'mle')
        
        with torch.no_grad():
            pbar = tqdm(range(0, len(all_data), batch_size), desc="Eval Batches") 
            for i in pbar:
                batch_indices = list(range(i, min(i + batch_size, len(all_data))))
                
                batch_data_fewshot = self.loader.create_masked_fewshot_batch(
                all_data, domain_wise_sequences, batch_indices,  self.device, mask_prob=0.0, batch_size=batch_size
                )
                if batch_data_fewshot is None:
                    continue
                # get the data from the dictionary of batch_data
                query_event_times = batch_data_fewshot['query_event_times']
                query_inter_event_times = batch_data_fewshot['query_inter_event_times']
                query_lengths = batch_data_fewshot['query_lengths']
                query_T_obs = batch_data_fewshot['query_T_obs']
                query_domain_ids = batch_data_fewshot['query_domain_ids']
                query_decoder_mask_positions = batch_data_fewshot['query_decoder_mask_positions']
                query_decoder_eos_mask_positions = batch_data_fewshot['query_decoder_eos_mask_positions']
                query_decoder_causal_mask = batch_data_fewshot['query_decoder_causal_mask']

                support_event_times = batch_data_fewshot['support_event_times']
                support_inter_event_times = batch_data_fewshot['support_inter_event_times']
                support_lengths = batch_data_fewshot['support_lengths']
                support_T_obs = batch_data_fewshot['support_T_obs']
                support_domain_ids = batch_data_fewshot['support_domain_ids']
                support_encoder_eos_mask_positions = batch_data_fewshot['support_encoder_eos_mask_positions']
                support_encoder_causal_mask = batch_data_fewshot['support_encoder_causal_mask']
                support_decoder_mask_positions = batch_data_fewshot['support_decoder_mask_positions']
                support_size = batch_data_fewshot['support_size']


                if query_decoder_mask_positions is None and query_decoder_eos_mask_positions is None:
                    query_decoder_src_key_padding_mask = None
                elif query_decoder_mask_positions is not None and query_decoder_eos_mask_positions is None:
                    query_decoder_src_key_padding_mask = query_decoder_mask_positions
                elif query_decoder_mask_positions is None and query_decoder_eos_mask_positions is not None:
                    query_decoder_src_key_padding_mask = query_decoder_eos_mask_positions
                else:
                    query_decoder_src_key_padding_mask = query_decoder_mask_positions * query_decoder_eos_mask_positions

                # Forward
                intensity = self.model(
                    query_event_times.unsqueeze(-1), query_inter_event_times.unsqueeze(-1),
                    support_event_times.unsqueeze(-1), support_inter_event_times.unsqueeze(-1),
                    causal_mask_decoder=query_decoder_causal_mask,
                    src_key_padding_mask_decoder=query_decoder_src_key_padding_mask,
                    causal_mask_encoder=support_encoder_causal_mask,
                    src_key_padding_mask_encoder=support_encoder_eos_mask_positions,
                    src_key_padding_mask_memory=support_decoder_mask_positions,
                    support_size=support_size
                )

                intensity = intensity.squeeze(-1).clamp(min=self.epsilon)

                if self.config.get('lambda_func_form', 'linear') == 'linear':
                    if loss_type == 'matching':
                        time_loss, num_time_events = self.compute_stabilized_matching_loss_linear(
                            intensity, query_event_times, query_lengths, query_T_obs, return_num_points=True
                        ) 
                    else:
                        time_loss, num_time_events = self.compute_stabilized_mle_loss_linear(
                            intensity, query_event_times, query_lengths, query_T_obs, return_num_points=True
                        )

                    forecast_loss, mae_loss, num_forecast_events = self.compute_mle_forecasting_loss_linear(
                        intensity[:, :-1], query_event_times[:, 1:], (1 - query_decoder_eos_mask_positions[:, 1:]).float(), return_num_points=True, return_mae=True
                    )
                elif self.config.get('lambda_func_form', 'linear') == 'exp':
                    intensity = torch.clamp(intensity, min=self.epsilon)

                    if loss_type == 'matching':
                        time_loss, num_time_events = self.compute_stabilized_matching_loss_exp(
                            intensity, query_event_times, query_lengths, query_T_obs, return_num_points=True
                        ) 
                    else:
                        time_loss, num_time_events = self.compute_stabilized_mle_loss_exp(
                            intensity, query_event_times, query_lengths, query_T_obs, return_num_points=True
                        )

                    forecast_loss, mae_loss, num_forecast_events = self.compute_mle_forecasting_loss_exp(
                        intensity[:, :-1], query_event_times[:, 1:], (1 - query_decoder_eos_mask_positions[:, 1:]).float(), return_num_points=True, return_mae=True
                    )

                total_loss = time_loss + self.config.get("fewshot_forecast_loss_weight", 1.0) * forecast_loss

                forecast_losses.append(forecast_loss.item() * num_forecast_events)
                time_losses.append(time_loss.item() * num_time_events)
                mae_losses.append(mae_loss.item() * num_forecast_events)

                num_time_losses.append(num_time_events)
                num_forecast_losses.append(num_forecast_events)
                num_batches += 1
                
                tqdm.set_postfix(pbar, {
                    'dev_fewshot_loss': total_loss.item(),
                    'dev_fewshot_time_loss': time_loss.item(),
                    'dev_fewshot_forecast_loss': forecast_loss.item(),
                    'dev_fewshot_mae_loss': mae_loss.item(),
                })
        
        # avg_loss = np.mean(total_losses) if total_losses else 0.0
        # avg_time_loss = np.mean(time_losses) if time_losses else 0.0
        # avg_type_accuracy = np.mean(type_accuracies) if type_accuracies else 0.0
        # avg_forecast_loss = np.mean(forecast_losses) if forecast_losses else 0.0
        avg_time_loss = np.sum(time_losses) / max(np.sum(num_time_losses), 1)
        avg_rmse = np.sqrt(np.sum(forecast_losses) / max(np.sum(num_forecast_losses), 1))
        avg_mae_loss = np.sum(mae_losses) / max(np.sum(num_forecast_losses), 1)
        avg_loss = avg_time_loss + self.config.get("fewshot_forecast_loss_weight", 1.0) * avg_rmse ** 2
        return {
            'fewshot_loss': avg_loss,
            'fewshot_surf_loss': avg_time_loss,
            'fewshot_time_rmse': avg_rmse,
            'fewshot_time_mae': avg_mae_loss,
            'fewshot_num_predictions': len(all_data)
        }


    def finetune_epoch(self, batch_size, mask_prob = 0.15):
        raise NotImplementedError("Finetuning not implemented for Few Shot Learning")
    
    def finetune(self, num_epochs: int, batch_size: int, mask_prob: float = 0.15):
        raise NotImplementedError("Finetuning not implemented for Few Shot Learning")
