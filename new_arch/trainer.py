from model import SurFModel
import os
import json
import time
import torch
# import hydra
import torch.nn.functional as F
try:
    from omegaconf import OmegaConf
except ImportError:
    OmegaConf = None
import numpy as np
import torch.optim as optim
from torch.optim.lr_scheduler import SequentialLR, LambdaLR, CosineAnnealingLR
from data import MultiDomainTPPDataLoader
from tqdm import tqdm
from typing import Tuple, List, Dict, Any, Optional
# from long_horizon_scheduler import LongHorizonScheduler

class SurFTrainer():
    def __init__(self, model: SurFModel, loader: MultiDomainTPPDataLoader, device: str, config: dict,
                 setup_logging: bool = True, weight_init: str = 'kaiming', do_weight_init=False):
        self.model = model.to(device)
        self.loader = loader
        self.config = config
        self.device = device
        self.epsilon = config.get('epsilon', 1e-4)

        # if self.config['long_horizon']['perform_long_horizon_loss']:
        #     self.perform_long_horizon_loss = True
        #     self.long_horizon_scheduler = LongHorizonScheduler(split=self.config['long_horizon']['split'], restart_window=self.config['long_horizon']['restart_window'])
        # else:
        #     self.perform_long_horizon_loss = False
        #     self.long_horizon_scheduler = None

        self.results_dir = config['results_dir']
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Enhanced tracking
        self.training_history = {
            'pretrain': {
                'epochs': [],
                'type_loss': [],
                'time_loss': [],
                'forecast_loss': [],
                'variance_loss': [],
                'total_loss': [],
                'learning_rate': [],
                'time_per_epoch': [],
                'dev_type_loss': [],
                'dev_time_loss': [],
                'dev_forecast_loss': [],
                'dev_variance_loss': [],
                'dev_total_loss': []
            },
            'finetune': {}
        }
        
        if setup_logging:
            self.setup_logging()

        if do_weight_init:
            self.model.init_weights(type=weight_init)
        
    def setup_logging(self):
        import logging
        
        log_dir = os.path.join(self.results_dir, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        
        log_file = os.path.join(log_dir, f'training_{time.strftime("%Y%m%d_%H%M%S")}.log')
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )

        if OmegaConf is not None and hasattr(self.config, '__class__') and 'DictConfig' in str(type(self.config)):
            config_dict = OmegaConf.to_container(self.config, resolve=True)
        elif isinstance(self.config, dict):
            config_dict = self.config
        else:
            config_dict = vars(self.config) if hasattr(self.config, '__dict__') else dict(self.config)
        self.logger = logging.getLogger(__name__)
        self.logger.info("="*80)
        self.logger.info("Enhanced Foundation Model Training")
        self.logger.info("="*80)
        self.logger.info(f"Configuration: {json.dumps(config_dict, indent=2)}")
        self.logger.info("="*80)
        
        self.metrics_log = os.path.join(log_dir, 'metrics.csv')
        with open(self.metrics_log, 'w') as f:
            f.write("phase,domain,epoch,batch,train_loss,surf_loss,recon_loss,dev_loss,"
                   "dev_accuracy,time_rmse,type_accuracy,learning_rate\n")


    def compute_stabilized_mle_loss_exp(self, intensity: torch.Tensor, event_times: torch.Tensor,
                                        lengths: torch.Tensor, T_obs: float, return_num_points: bool = False):
        """Stabilized MLE loss with better numerical properties"""

        future_lambdas = torch.gather(intensity, 1, lengths.clamp(min=0).unsqueeze(1)).squeeze(1)
        betas = -torch.log(intensity[:, 1:-1] / intensity[:, :-2]) / (event_times[:, 2:] - event_times[:, 1:-1]).clamp(min=self.epsilon)
        betas = torch.cat([betas, future_lambdas.unsqueeze(1)], dim=1) # this last element is only used as a dummy here to ensure slopes is the right shape for later computations
        betas = torch.clamp(torch.abs(betas), min=self.epsilon) * torch.sign(betas) 
        betas = torch.where(betas == 0, torch.tensor(self.epsilon, device=intensity.device), betas)

        intensity = intensity[:, :-1]
        event_times = event_times[:, 1:]

        batch_size, max_len = event_times.shape
        device = event_times.device

        intensities = intensity.squeeze(-1)
        betas = betas.squeeze(-1)

        # Integral from 0 to t₁
        first_times = event_times[:, 0].clamp(min=self.epsilon)
        first_lambdas = torch.zeros_like(first_times) + 1  # Take the first intensity to be 1
        first_betas = -torch.log(intensity[:, 0] / first_lambdas) / first_times
        first_betas = torch.clamp(torch.abs(first_betas), min=self.epsilon) * torch.sign(first_betas)
        first_betas = torch.where(first_betas == 0, torch.tensor(self.epsilon, device=device), first_betas)
        if torch.isnan(first_betas).any():
            print("NaN detected in first_betas computation")

        first_integral = (first_lambdas / first_betas) * (1 - torch.exp(-first_betas * first_times))
        first_mask = (lengths > 0).float()
        total_integral = (first_integral * first_mask).sum()
        if torch.isnan(total_integral).any():
            print("NaN detected in total_integral computation")

        # Intervals
        if max_len > 1:
            inter_times = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=self.epsilon)
            
            lambda_i_minus_1 = intensities[:, :-1]
            beta_i_minus_1 = betas[:, :-1]
            integral_term = (lambda_i_minus_1 / beta_i_minus_1) * (1 - torch.exp(-beta_i_minus_1 * inter_times))

            interval_mask = torch.arange(max_len - 1, device=device)[None, :] < (lengths - 1)[:, None]
            total_integral = total_integral + (integral_term * interval_mask.float()).sum()
        
        # Survival
        last_event_idx = (lengths - 1).clamp(min=0)
        last_times = torch.gather(event_times, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_lambdas = torch.gather(intensities, 1, last_event_idx.unsqueeze(1)).squeeze(1) # these are lambda values at last_times
        
        last_betas = -torch.log(future_lambdas / last_lambdas) / (T_obs - last_times).clamp(min=self.epsilon)
        last_betas = torch.clamp(torch.abs(last_betas), min=self.epsilon) * torch.sign(last_betas)
        last_betas = torch.where(last_betas == 0, torch.tensor(self.epsilon, device=device), last_betas)
        
        survival_time = (T_obs - last_times).clamp(min=self.epsilon)
        survival_term = ((last_lambdas / last_betas) * (1 - torch.exp(-last_betas * survival_time))).sum()
        
        # Log-likelihood
        event_mask = torch.arange(max_len, device=device)[None, :] < lengths[:, None]
        log_likelihood = (torch.log(intensities) * event_mask.float()).sum()
        if torch.isnan(log_likelihood).any() or torch.isinf(log_likelihood).any():
            print("NaN detected in log_likelihood computation")

        if torch.isnan(total_integral).any() or torch.isinf(total_integral).any():
            print("NaN detected before final time_nll computation")
        
        num_events = event_mask.sum().item()
        time_nll = (total_integral + survival_term - log_likelihood) / max(num_events, 1)

        if return_num_points:
            return time_nll, max(num_events, 1)
        
        return time_nll

    def compute_stabilized_mle_loss_linear(self, lambdas: torch.Tensor, alphas: torch.Tensor, event_times: torch.Tensor,
                                    lengths: torch.Tensor, T_obs: float, return_num_points: bool = False):
        """
        SurF MLE loss with piecewise-linear intensity (paper formula).
        
        λ(s) = λ_{i-1} + α_{i-1}·(s - t_{i-1}) on [t_{i-1}, t_i]
        ∫_{t_{i-1}}^{t_i} λ(s) ds = λ_{i-1}·τ_i + 0.5·α_{i-1}·τ_i²
        
        L = Σ_i (λ_{i-1}·τ_i + 0.5·α_{i-1}·τ_i²) + λ_N·(T-t_N) + 0.5·α_N·(T-t_N)² - Σ_i log λ(t_i)
        """
        batch_size, max_len = event_times.shape
        device = event_times.device

        lambdas = lambdas.squeeze(-1).clamp(min=self.epsilon)
        alphas = alphas.squeeze(-1)  # slope can be negative

        tau = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=self.epsilon)  # (batch, max_len-1)

        # Exact integral per interval: λ_{j}·τ_j + 0.5·α_j·τ_j²  (position j = start of interval)
        integral_per_interval = lambdas[:, :-1] * tau + 0.5 * alphas[:, :-1] * (tau ** 2)

        interval_mask = torch.arange(max_len - 1, device=device)[None, :] < lengths[:, None]
        total_integral = (integral_per_interval * interval_mask.float()).sum()

        # Survival: λ_N·(T-t_N) + 0.5·α_N·(T-t_N)²
        last_lambdas = torch.gather(lambdas, 1, lengths.clamp(min=0).unsqueeze(1)).squeeze(1)
        last_alphas = torch.gather(alphas, 1, lengths.clamp(min=0).unsqueeze(1)).squeeze(1)
        last_times = torch.gather(event_times, 1, lengths.clamp(min=0).unsqueeze(1)).squeeze(1)
        survival_time = (T_obs - last_times).clamp(min=0.0)
        survival_term = (last_lambdas * survival_time + 0.5 * last_alphas * (survival_time ** 2)).sum()

        event_mask = torch.arange(max_len - 1, device=device)[None, :] < lengths[:, None]
        log_likelihood = (torch.log(lambdas[:, 1:].clamp(min=self.epsilon)) * event_mask.float()).sum()

        num_events = event_mask.sum().item()
        time_nll = (total_integral + survival_term - log_likelihood) / max(num_events, 1)

        if return_num_points:
            return time_nll, max(num_events, 1)

        return time_nll

    def compute_stabilized_matching_loss_exp(self, intensity: torch.Tensor, betas: torch.Tensor, event_times: torch.Tensor, lengths: torch.Tensor, T_obs: float,
                                             return_num_points: bool = False):

        """
        Stabilized matching loss with direct integrated intensity formulation.
        L = sum (Δz_i - 1)^2 + (Δz_survival)^2
        where Δz_i = (λ_{i-1}/β_{i-1}) * (1 - exp(β_{i-1} * τ_i))
        """
        # TODO: use logsum properties if you have exp in both numerator and denominator, and of them is a summation
        # TODO: remove hardcoded numbers and add it in config
        batch_size, max_len = event_times.shape
        device = event_times.device
        epsilon = 1e-6
        
        # Clamp intensities and betas for numerical stability
        intensities = intensity.squeeze(-1).clamp(min=self.epsilon, max=100.0)
        betas = betas.squeeze(-1).clamp(min=-5.0, max=5.0)
        
        # --- 1. Interval Loss (for i=2 to N) ---
        interval_loss = torch.tensor(0.0, device=device)
        if max_len > 1:
            # Compute inter-arrival times
            inter_times = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=self.epsilon)
            
            # Get intensity and beta from previous event
            lambda_i_minus_1 = intensities[:, :-1]
            beta_i_minus_1 = betas[:, :-1]
            
            # Compute integrated intensity: Δz_i = (λ_{i-1}/β_{i-1}) * (1 - exp(β_{i-1} * τ_i))
            integrated_intensity = (lambda_i_minus_1 / beta_i_minus_1) * (1 - torch.exp(beta_i_minus_1 * inter_times))
            
            # Direct squared error: (Δz_i - 1)²
            # Target is 1 because Δz_i should be exponential(1) with E[Δz_i] = 1
            squared_error = (integrated_intensity - 1.0) ** 2
            
            # Mask for valid intervals
            interval_mask = torch.arange(max_len - 1, device=device)[None, :] < (lengths - 1)[:, None]
            interval_loss = (squared_error * interval_mask.float()).sum()
        
        # --- 2. Survival Loss (from t_N to T) ---
        last_event_idx = (lengths - 1).clamp(min=0)
        last_times = torch.gather(event_times, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_lambdas = torch.gather(intensities, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        last_betas = torch.gather(betas, 1, last_event_idx.unsqueeze(1)).squeeze(1)
        # Compute survival period duration
        survival_time = (T_obs - last_times).clamp(min=0.0)
        # Compute integrated intensity in survival period: Δz_surv = (λ_N/β_N) * (1 - exp(β_N * (T-t_N)))
        survival_integrated_intensity = (last_lambdas / last_betas) * (1 - torch.exp(last_betas * survival_time))
        # Loss: (Δz_surv)² (target is 0 since no events should occur)
        survival_loss = (survival_integrated_intensity ** 2).sum()
        # --- 3. Combine and Normalize ---
        # Normalize time loss by number of intervals
        num_intervals = (lengths - 1).clamp(min=0).sum().item() + batch_size  # inter-event + survival
        time_loss = (interval_loss + survival_loss) / max(num_intervals, 1)
        if return_num_points:
            return time_loss, max(num_intervals, 1)
        return time_loss
    

    def compute_stabilized_matching_loss_linear(self, intensity: torch.Tensor, alphas: torch.Tensor, event_times: torch.Tensor,
                                    lengths: torch.Tensor, T_obs: float, return_num_points: bool = False):
        """
        SurF intensity matching loss with piecewise-linear intensity (paper formula).
        
        L = Σ_{i=2}^N (Δz_i - 1)² + (Δz_surv)²
        where Δz_i = λ_{i-1}·τ_i + 0.5·α_{i-1}·τ_i²  (exact integral)
        """
        batch_size, max_len = event_times.shape
        device = event_times.device

        intensities = intensity.squeeze(-1).clamp(min=self.epsilon, max=100.0)
        alphas = alphas.squeeze(-1)

        tau = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=self.epsilon)  # (batch, max_len-1)

        # Exact integrated intensity: Δz = λ_j·τ_j + 0.5·α_j·τ_j²
        delta_z = intensities[:, :-1] * tau + 0.5 * alphas[:, :-1] * (tau ** 2)

        squared_error = (delta_z - 1.0) ** 2

        interval_mask = (torch.arange(max_len - 1, device=device)[None, :] >= 1) & \
                        (torch.arange(max_len - 1, device=device)[None, :] < lengths[:, None])
        interval_loss = (squared_error * interval_mask.float()).sum()

        # Survival: Δz_surv = λ_N·(T-t_N) + 0.5·α_N·(T-t_N)²
        last_lambdas = torch.gather(intensities, 1, lengths.clamp(min=0).unsqueeze(1)).squeeze(1)
        last_alphas = torch.gather(alphas, 1, lengths.clamp(min=0).unsqueeze(1)).squeeze(1)
        last_times = torch.gather(event_times, 1, lengths.clamp(min=0).unsqueeze(1)).squeeze(1)
        survival_time = (T_obs - last_times).clamp(min=0.0)
        survival_delta_z = last_lambdas * survival_time + 0.5 * last_alphas * (survival_time ** 2)
        survival_loss = (survival_delta_z ** 2).sum()

        num_intervals = interval_mask.sum().item() + batch_size
        time_loss = (interval_loss + survival_loss) / max(num_intervals, 1)

        if return_num_points:
            return time_loss, max(num_intervals, 1)
        return time_loss
    
    def compute_type_loss(self, type_outputs: torch.Tensor, true_types: torch.Tensor, all_type_embeddings: torch.Tensor, lengths: torch.Tensor,
                          return_type_accuracy: bool = False, return_num_points: bool = False) -> torch.Tensor:
        """
        Compute type prediction loss   
        Args:
            type_outputs: Tensor of shape (batch_size, max_len, type_embedding_dim)
            true_types: Tensor of shape (batch_size, max_len) with true type indices
            all_type_embeddings: Tensor of shape (num_types, type_embedding_dim)
            lengths: Tensor of shape (batch_size,) with actual sequence lengths     
        """
        batch_size, max_len, _ = type_outputs.shape
        num_types = all_type_embeddings.size(0)
        
        # compute dot product between outputs and all_type_embeddings for every combination
        type_logits = torch.bmm(type_outputs, all_type_embeddings.transpose(0, 1).unsqueeze(0).expand(batch_size, -1, -1)) # (batch_size, max_len, num_types)

        type_loss = F.cross_entropy(type_logits.reshape(-1, num_types), true_types.reshape(-1), ignore_index=0)
        # type_loss = type_loss.view(batch_size, max_len)

        # compute type accuracy
        type_preds = type_logits.argmax(dim=-1)
        type_accuracy = (type_preds == true_types).float().sum() / max(lengths.sum().float(), 1.0)

        if return_num_points:
            if return_type_accuracy:
                return type_loss, type_accuracy, max(lengths.sum().item(), 1)
            return type_loss, max(lengths.sum().item(), 1)
        else:
            if return_type_accuracy:
                return type_loss, type_accuracy
            return type_loss

    def _sample_inter_time_linear(self, lambdas: torch.Tensor, alphas: torch.Tensor, device: torch.device) -> torch.Tensor:
        """
        Sample inter-arrival time from piecewise-linear intensity: λ·Δt + 0.5·α·Δt² = z, z ~ Exp(1).
        Solution: Δt = (-λ + sqrt(λ² + 2·α·z)) / α  when |α| > ε; else Δt = z / λ.
        """
        u = torch.rand(lambdas.shape, device=device).clamp(min=self.epsilon)
        z = -torch.log(u)
        discriminant = lambdas ** 2 + 2 * alphas * z
        use_quadratic = (alphas.abs() > self.epsilon) & (discriminant > 0)
        safe_discriminant = discriminant.clamp(min=0.0)
        safe_alpha = torch.where(alphas.abs() > self.epsilon, alphas, torch.full_like(alphas, self.epsilon))
        inter_quadratic = (-lambdas + torch.sqrt(safe_discriminant)) / safe_alpha
        inter_constant = z / lambdas.clamp(min=self.epsilon)
        inter_times = torch.where(use_quadratic, inter_quadratic, inter_constant)
        return inter_times.clamp(min=self.epsilon)

    def compute_matching_forecasting_loss_linear(self, lambdas: torch.Tensor, alphas: torch.Tensor, event_times:torch.Tensor, mask:torch.Tensor, return_num_points: bool = False, return_mae: bool = False) -> torch.Tensor:
        """
        One-step-ahead forecasting loss using inverse transform sampling (paper formula).
        
        Piecewise-linear: λ·Δt + 0.5·α·Δt² = z, z ~ Exp(1)  =>  Δt = (-λ + sqrt(λ² + 2·α·z)) / α.
        
        Args:
            lambdas, alphas: intensity and slope at each position (batch, max_len)
            event_times: [t_1, t_2, ..., t_N, 0, ...]; mask: valid event indicator
        """
        batch_size, max_len = event_times.shape
        device = event_times.device

        lambdas = lambdas.squeeze(-1).clamp(min=self.epsilon)
        alphas = alphas.squeeze(-1)

        # At position j we predict next event; use λ_j and α_j for interval starting at j
        rate = lambdas[:, :-1].clamp(min=self.epsilon)  # (batch, max_len-1)
        slope = alphas[:, :-1]

        inter_times = self._sample_inter_time_linear(rate, slope, device)

        pred_times = event_times[:, :-1] + inter_times

        valid_mask = mask[:, 1:]
        num_valid = torch.sum(valid_mask).clamp(min=1)
        time_loss = F.mse_loss(pred_times * valid_mask, event_times[:, 1:] * valid_mask, reduction='sum') / num_valid

        if return_mae:
            mae_loss = F.l1_loss(pred_times * valid_mask, event_times[:, 1:] * valid_mask, reduction='sum') / num_valid
            if return_num_points:
                return time_loss, mae_loss, num_valid.item()
            return time_loss, mae_loss
        else:
            if return_num_points:
                return time_loss, num_valid.item()
            return time_loss

    def compute_mle_forecasting_loss_linear(self, lambdas: torch.Tensor, alphas: torch.Tensor, event_times:torch.Tensor, mask:torch.Tensor, return_num_points: bool = False, return_mae: bool = False) -> torch.Tensor:
        """
        One-step-ahead forecasting loss (same as matching; uses quadratic formula for piecewise-linear).
        """
        return self.compute_matching_forecasting_loss_linear(lambdas, alphas, event_times, mask, return_num_points=return_num_points, return_mae=return_mae)
        
    # def compute_mle_forecasting_loss_linear_long_horizon(self, lambdas: torch.Tensor, event_times:torch.Tensor, mask:torch.Tensor, horizons: List[int], return_num_points: bool = False, return_mae: bool = False) -> torch.Tensor:
        
        
    #     pass
        
    def compute_mle_forecasting_loss_exp(self, lambdas: torch.Tensor, event_times:torch.Tensor, mask:torch.Tensor, return_num_points: bool = False, return_mae: bool = False) -> torch.Tensor:
        """
        Compute forecasting loss using negative log-likelihood for exponential distribution
        Args:
            lambdas: Tensor of shape (batch_size, max_len, 1) with predicted intensities
            event_times: Tensor of shape (batch_size, max_len) with true event times
            mask: Tensor of shape (batch_size, max_len) indicating valid events
        """
        device = event_times.device

        lambdas = lambdas.squeeze(-1).clamp(min=self.epsilon)  # (batch_size, max_len)

        u = torch.rand(lambdas[:, :-1].shape).to(device)
        z = -torch.log(u).to(device)

        inter_times_numerator =(z * torch.log(lambdas[:, 1:] / lambdas[:, :-1]))
        inter_times_denominator = -lambdas[:, :-1] * (1 - lambdas[:, 1:] / lambdas[:, :-1])
        inter_times = inter_times_numerator / inter_times_denominator.clamp(min=self.epsilon)

        inter_times = torch.clamp(inter_times, self.epsilon, None)

        pred_times = event_times[:, :-1] + inter_times  # (batch_size, max_len-1)
        
        time_loss = F.mse_loss(pred_times * mask[:, 1:], event_times[:, 1:] * mask[:, 1:], reduction='sum') / torch.sum(mask[:, 1:])

        if return_mae:
            mae_loss = F.l1_loss(pred_times * mask[:, 1:], event_times[:, 1:] * mask[:, 1:], reduction='sum') / torch.sum(mask[:, 1:])        
            if return_num_points:
                return time_loss, mae_loss, torch.sum(mask[:, 1:]).item()
            return time_loss, mae_loss
        else:
            if return_num_points:
                return time_loss, torch.sum(mask[:, 1:]).item()
            return time_loss
        
    def compute_variance_loss(self, lambdas, event_times, mask, alphas: Optional[torch.Tensor] = None, return_num_points: bool = False) -> torch.Tensor:
        """
        Regularization loss: penalizes deviation of integrated intensity from 1.
        
        If alphas is provided (piecewise-linear): Δz = λ·τ + 0.5·α·τ².
        Else (piecewise-constant): Δz = 0.5 * (I_j + I_{j+1}) * τ (trapezoidal).
        """
        lambdas = lambdas.squeeze(-1).clamp(min=self.epsilon)
        tau = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=self.epsilon)  # (batch, max_len-1)
        if alphas is not None:
            alphas = alphas.squeeze(-1)
            delta_z = lambdas[:, :-1] * tau + 0.5 * alphas[:, :-1] * (tau ** 2)
        else:
            delta_z = 0.5 * (lambdas[:, :-1] + lambdas[:, 1:]) * tau

        # Clamp so log is always finite (delta_z can be negative or near-zero with large negative slopes)
        safe_delta = torch.clamp(delta_z + self.epsilon, min=1e-6, max=1e6)
        loss_per_interval = torch.square(torch.log(safe_delta))
        num_valid = mask.sum().clamp(min=1)
        loss = (loss_per_interval * mask).sum() / num_valid

        if return_num_points:
            return loss, num_valid.item()
        return loss

    def compute_matching_forecasting_loss_exp(self, lambdas: torch.Tensor, event_times:torch.Tensor, mask:torch.Tensor, return_num_points: bool = False, return_mae: bool = False) -> torch.Tensor:
        """
        Compute forecasting loss using negative log-likelihood for exponential distribution
        Args:
            lambdas: Tensor of shape (batch_size, max_len, 1) with predicted intensities
            event_times: Tensor of shape (batch_size, max_len) with true event times
            mask: Tensor of shape (batch_size, max_len) indicating valid events
        """
        device = event_times.device

        lambdas = lambdas.squeeze(-1).clamp(min=self.epsilon)  # (batch_size, max_len)

        lambdas = lambdas[:, :-1]  # (batch_size, max_len-1)

        u = torch.rand(lambdas.shape).to(device)
        z = -torch.log(u).to(device)

        inter_times_numerator =(z * torch.log(lambdas[:, 1:] / lambdas[:, :-1]))
        inter_times_denominator = -lambdas[:, :-1] * (1 - lambdas[:, 1:] / lambdas[:, :-1])
        inter_times = inter_times_numerator / inter_times_denominator

        inter_times = torch.where(inter_times < 0, z / lambdas, inter_times)

        inter_times = torch.clamp(inter_times, self.epsilon, None)

        pred_times = event_times[:, :-1] + inter_times  # (batch_size, max_len-1)
        
        time_loss = F.mse_loss(pred_times * mask[:, 1:], event_times[:, 1:] * mask[:, 1:], reduction='sum') / torch.sum(mask[:, 1:])

        if return_mae:
            mae_loss = F.l1_loss(pred_times * mask[:, 1:], event_times[:, 1:] * mask[:, 1:], reduction='sum') / torch.sum(mask[:, 1:])        
            if return_num_points:
                return time_loss, mae_loss, torch.sum(mask[:, 1:]).item()
            return time_loss, mae_loss
        else:
            if return_num_points:
                return time_loss, torch.sum(mask[:, 1:]).item()
            return time_loss

    
    def pretrain_epoch(self, batch_size: int, mask_prob: float = 0.15):
        """Pre-training epoch"""

        self.model.train()
        
        combined_data = self.loader.get_combined_data('train')
        indices = np.random.permutation(len(combined_data))
        
        total_time_loss = 0.0
        total_type_loss = 0.0
        total_forecast_loss = 0.0
        total_variance_loss = 0.0
        total_combined_loss = 0.0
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
            type_logits, intensity, slopes = self.model(
                event_times.unsqueeze(-1), inter_event_times.unsqueeze(-1), event_types, causal_mask, src_key_padding_mask
            )

            
            intensity = intensity.clamp(min=self.epsilon).squeeze(-1)
            slopes = slopes.squeeze(-1)

            if self.config.get('lambda_func_form', 'linear') == 'linear':
                
                if loss_type == 'matching':
                    time_loss = self.compute_stabilized_matching_loss_linear(
                        intensity, slopes, event_times, lengths, T_obs
                    )
                else:
                    time_loss = self.compute_stabilized_mle_loss_linear(
                        intensity, slopes, event_times, lengths, T_obs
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

            variance_loss = self.compute_variance_loss(
                intensity, event_times, (1 - eos_mask_positions[:, 1:]).float(),
                alphas=slopes if self.config.get('lambda_func_form', 'linear') == 'linear' else None
            )

            if self.config.get('lambda_func_form', 'linear') == 'linear':
                if loss_type == 'matching':
                    forecast_loss = self.compute_matching_forecasting_loss_linear(
                        intensity[:, :-1], slopes[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                    )
                else:
                    forecast_loss = self.compute_mle_forecasting_loss_linear(
                        intensity[:, :-1], slopes[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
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
            forecast_loss = torch.sqrt(forecast_loss)
            
            forecast_weight = self.config.get('forecast_loss_weight', 1.0)
            type_weight = self.config.get('type_loss_weight', 1.0)
            variance_weight = self.config.get('variance_loss_weight', 1.0)
            # Use 0 for variance in combined_loss when nan/inf so we don't skip the batch
            variance_for_total = variance_loss if (torch.isfinite(variance_loss).item()) else torch.tensor(0.0, device=variance_loss.device, dtype=variance_loss.dtype)
            combined_loss = time_loss + forecast_weight * forecast_loss + type_weight * type_loss + variance_for_total * variance_weight
            # Check for NaN (only skip if non-variance losses are invalid)
            if torch.isnan(combined_loss) or torch.isinf(combined_loss):
                if torch.isnan(time_loss) or torch.isinf(time_loss):
                    self.logger.warning(f"NaN/Inf time loss detected in batch {num_batches}, skipping")
                if torch.isnan(type_loss) or torch.isinf(type_loss):
                    self.logger.warning(f"NaN/Inf type loss detected in batch {num_batches}, skipping")
                if torch.isnan(forecast_loss) or torch.isinf(forecast_loss):
                    self.logger.warning(f"NaN/Inf forecast loss detected in batch {num_batches}, skipping")
                if torch.isnan(variance_loss) or torch.isinf(variance_loss):
                    self.logger.warning(f"NaN/Inf variance loss detected in batch {num_batches}, using 0 in total")
                print("Losses:", time_loss.item(), type_loss.item(), forecast_loss.item(), variance_loss.item())
                num_batches += 1
                continue
            
            # Backward
            combined_loss.backward()

            with torch.no_grad():
                grad_norms = [(name, param.grad.norm().item()) for name, param in self.model.named_parameters() if param.grad is not None]
                grad_norms.sort(key=lambda x: x[1], reverse=True)
                top_3_grads = grad_norms[:3]
                calc_grad_norm = torch.sqrt(torch.sum(torch.tensor([param.grad.norm().item()**2 for param in self.model.parameters() if param.grad is not None])))
                top_3_grads = [(name, round(norm, 4)) for name, norm in top_3_grads]
            

            orig_grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            # get name of params with 3 biggest grad norms

            total_time_loss += time_loss.item()
            total_type_loss += type_loss.item()
            total_forecast_loss += forecast_loss.item()
            total_variance_loss += (variance_loss.item() if torch.isfinite(variance_loss).item() else 0.0)
            total_combined_loss += combined_loss.item()
            num_batches += 1

            tqdm.set_postfix(pbar, {
                'train_loss': combined_loss.item(),
                'time_loss': time_loss.item(),
                'type_loss': type_loss.item(),
                'forecast_loss': forecast_loss.item(),
                'variance_loss': variance_loss.item(),
                'orig_grad_norm': round(orig_grad_norm.item(), 4),
                'calc_grad_norm': round(calc_grad_norm.item(), 4),
                'top_3_grads': top_3_grads
            })
            
            # Log batch metrics
            if num_batches % 50 == 0:
                self.log_metrics('pretrain', 'all_domains', -1, num_batches, {
                    'train_loss': combined_loss.item(),
                    'time_loss': time_loss.item(),
                    'type_loss': type_loss.item(),
                    'forecast_loss': forecast_loss.item(),
                    'variance_loss': variance_loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })

        avg_time = total_time_loss / max(num_batches, 1)
        avg_type = total_type_loss / max(num_batches, 1)
        avg_forecast = total_forecast_loss / max(num_batches, 1)
        avg_variance = total_variance_loss / max(num_batches, 1)
        avg_total = total_combined_loss / max(num_batches, 1)
        return avg_time, avg_type, avg_forecast, avg_variance, avg_total

    
    def pretrain(self, num_epochs: int, batch_size: int, learning_rate: float, patience: int = 10, early_stopping_min_epochs: int = 10,
                  model_save_name:str = 'pretrained_foundation.pth', perform_early_stopping: bool = False, min_lr = 1e-6):
        """Multi-domain pre-training with detailed tracking"""
        self.logger.info("\n" + "="*80)
        self.logger.info("PHASE 1: MULTI-DOMAIN PRE-TRAINING")
        self.logger.info("="*80)
        
        # self.model.unfreeze_all()
        # self.optimizer = optim.AdamW(
        #     self.model.parameters(), 
        #     lr=learning_rate,
        #     weight_decay=self.config.get('weight_decay', 1e-4)
        # )
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=learning_rate,
        )
        
        # self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        #     self.optimizer, T_0=10, T_mult=2
        # )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=num_epochs, eta_min=min_lr
        )
        
        best_loss = float('inf')
        best_dev_loss = float('inf')
        patience_counter = 0
        all_domains = list(self.loader.domains.keys())
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            time_loss, type_loss, forecast_loss, variance_loss, total_loss = self.pretrain_epoch(batch_size, self.config.get('mask_prob', 0.15))

            dev_metrics = self.evaluate(all_domains,'dev', batch_size)
            dev_time_loss = dev_metrics['surf_loss']
            dev_type_loss = dev_metrics['type_loss']
            dev_forecast_loss = dev_metrics['time_rmse']**2
            dev_variance_loss = dev_metrics['variance_loss']
            dev_total_loss = dev_metrics['loss']
            
            self.scheduler.step()
            epoch_time = time.time() - epoch_start
            
            # Track history
            self.training_history['pretrain']['epochs'].append(epoch)
            self.training_history['pretrain']['time_loss'].append(time_loss)
            self.training_history['pretrain']['type_loss'].append(type_loss)
            self.training_history['pretrain']['forecast_loss'].append(forecast_loss)
            self.training_history['pretrain']['variance_loss'].append(variance_loss)
            self.training_history['pretrain']['total_loss'].append(total_loss)
            self.training_history['pretrain']['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            self.training_history['pretrain']['time_per_epoch'].append(epoch_time)
            self.training_history['pretrain']['dev_time_loss'].append(dev_time_loss)
            self.training_history['pretrain']['dev_type_loss'].append(dev_type_loss)
            self.training_history['pretrain']['dev_forecast_loss'].append(dev_forecast_loss)
            self.training_history['pretrain']['dev_variance_loss'].append(dev_variance_loss)
            self.training_history['pretrain']['dev_total_loss'].append(dev_total_loss)

            # Log metrics
            self.log_metrics('pretrain', 'all_domains', epoch, -1, {
                'train_loss': total_loss,
                'time_loss': time_loss,
                'type_loss': type_loss,
                'forecast_loss': forecast_loss,
                'variance_loss': variance_loss,
                'dev_loss': dev_total_loss,
                'dev_time_loss': dev_time_loss,
                'dev_type_loss': dev_type_loss,
                'dev_forecast_loss': dev_forecast_loss,
                'dev_variance_loss': dev_variance_loss,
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
                f"Time: {time_loss:.6f} | Type: {type_loss:.6f} | Forecast: {forecast_loss:.6f} | Variance: {variance_loss:.6f} | "
                f"Total: {total_loss:.6f} | Time: {epoch_time:.2f}s | "
                f"LR: {self.optimizer.param_groups[0]['lr']:.2e}"
            )
            self.logger.info(
                f" Dev Metrics - Epoch {epoch:3d}/{num_epochs} | "
                f"Time: {dev_time_loss:.6f} | Type: {dev_type_loss:.6f} | Forecast: {dev_forecast_loss:.6f} | Variance: {dev_variance_loss:.6f} | "
                f"Total: {dev_total_loss:.6f}"
            )

            if patience_counter >= patience and epoch >= early_stopping_min_epochs and perform_early_stopping:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        # If we never saved (e.g. dev loss was always nan), save current model so script can load
        if best_dev_loss == float('inf') or (best_dev_loss != best_dev_loss):
            self.logger.info("Saving final model (no valid dev loss improvement).")
            torch.save(self.model.state_dict(),
                      os.path.join(self.results_dir, model_save_name))
        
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
        total_variance_loss = 0.0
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
            type_logits, intensity, slopes = self.model(
                event_times.unsqueeze(-1), inter_event_times.unsqueeze(-1), event_types, causal_mask, eos_mask_positions
            )

            intensity = intensity.squeeze(-1).clamp(min=self.epsilon)
            slopes = slopes.squeeze(-1)
            
            # Compute loss
            if self.config.get('lambda_func_form', 'linear') == 'linear':
                # Compute losses
                if loss_type == 'matching':
                    time_loss = self.compute_stabilized_matching_loss_linear(
                        intensity, slopes, event_times, lengths, T_obs
                    )
                else:
                    time_loss = self.compute_stabilized_mle_loss_linear(
                        intensity, slopes, event_times, lengths, T_obs
                    )
            elif self.config.get('lambda_func_form', 'linear') == 'exp':
                # Compute losses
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

            variance_loss = self.compute_variance_loss(
                intensity, event_times, (1 - eos_mask_positions[:, 1:]).float(),
                alphas=slopes if self.config.get('lambda_func_form', 'linear') == 'linear' else None
            )

            if self.config.get('lambda_func_form', 'linear') == 'linear':
                if loss_type == 'matching':
                    forecast_loss = self.compute_matching_forecasting_loss_linear(
                        intensity[:, :-1], slopes[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                    )
                else:
                    forecast_loss = self.compute_mle_forecasting_loss_linear(
                        intensity[:, :-1], slopes[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                    )
            elif self.config.get('lambda_func_form', 'linear') == 'exp':
                forecast_loss = self.compute_mle_forecasting_loss_exp(
                    intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                )
            forecast_loss = torch.sqrt(forecast_loss)
            forecast_weight = self.config.get('forecast_loss_weight', 1.0)
            type_weight = self.config.get('type_loss_weight', 1.0)
            variance_weight = self.config.get('variance_loss_weight', 1.0)
            variance_for_total = variance_loss if (torch.isfinite(variance_loss).item()) else torch.tensor(0.0, device=variance_loss.device, dtype=variance_loss.dtype)
            combined_loss = time_loss + forecast_weight * forecast_loss + type_weight * type_loss + variance_for_total * variance_weight

            if torch.isnan(combined_loss) or torch.isinf(combined_loss):
                self.logger.warning(f"NaN/Inf loss in fine-tuning batch {num_batches}, skipping")
                continue
            
            # Backward
            combined_loss.backward()
            with torch.no_grad():
                grad_norms = [(name, param.grad.norm().item()) for name, param in self.model.named_parameters() if param.grad is not None]
                grad_norms.sort(key=lambda x: x[1], reverse=True)
                top_3_grads = grad_norms[:3]
                calc_grad_norm = torch.sqrt(torch.sum(torch.tensor([param.grad.norm().item()**2 for param in self.model.parameters() if param.grad is not None])))
                top_3_grads = [(name, round(norm, 4)) for name, norm in top_3_grads]

            orig_grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()


            total_combined_loss += combined_loss.item()
            total_time_loss += time_loss.item()
            total_type_loss += type_loss.item()
            total_forecast_loss += forecast_loss.item()
            total_variance_loss += (variance_loss.item() if torch.isfinite(variance_loss).item() else 0.0)
            num_batches += 1

            tqdm.set_postfix(pbar, {
                'train_loss': combined_loss.item(),
                'time_loss': time_loss.item(),
                'type_loss': type_loss.item(),
                'forecast_loss': forecast_loss.item(),
                'variance_loss': variance_loss.item(),
                'orig_grad_norm': round(orig_grad_norm.item(), 4),
                'calc_grad_norm': round(calc_grad_norm.item(), 4),
                'top_3_grads': top_3_grads
            })
            
            # Log batch metrics
            if num_batches % 20 == 0:
                self.log_metrics('finetune', domain_name, -1, num_batches, {
                    'train_loss': combined_loss.item(),
                    'time_loss': time_loss.item(),
                    'type_loss': type_loss.item(),
                    'forecast_loss': forecast_loss.item(),
                    'variance_loss': variance_loss.item(),
                    'learning_rate': self.optimizer.param_groups[0]['lr']
                })

        avg_time = total_time_loss / max(num_batches, 1)
        avg_type = total_type_loss / max(num_batches, 1)
        avg_forecast = total_forecast_loss / max(num_batches, 1)
        avg_variance = total_variance_loss / max(num_batches, 1)
        avg_total = total_combined_loss / max(num_batches, 1)

        return avg_total, avg_time, avg_type, avg_forecast, avg_variance


    def finetune_on_domain(self, domain_name: str, num_epochs: int, batch_size: int,
                          finetune_lr: float, backbone_lr_factor: float, patience: int = 10,
                           early_stopping_min_epochs: int = 10, perform_early_stopping: bool = False,
                           warmup_start_factor: float = 0.1, warmup_end_factor: float = 1.0, 
                           warmup_total_iters: int = 5, min_lr: float = 1e-6):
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

            # Use different learning rates for different parameter groups
        backbone_params = []
        head_params = []
    
        for name, param in self.model.named_parameters():
            if 'pred_net' in name or 'type_predictor' in name or 'intensity' in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
        
        # finetune_lr = self.config.get('finetune_lr', 1e-4)
        # backbone_lr_factor = self.config.get('backbone_lr_factor', 0.1)  # 10x smaller for backbone
        
        self.optimizer = torch.optim.Adam([
            {'params': backbone_params, 'lr': finetune_lr * backbone_lr_factor},
            {'params': head_params, 'lr': finetune_lr}
        ])
        
        # self.model.unfreeze_all()
        # trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        # self.logger.info(f"✓ Training all parameters: {trainable:,}")
        
        # # Optimizer
        # trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        # self.optimizer = optim.Adam(trainable_params, lr=learning_rate)
        
        warmup_scheduler = LambdaLR(self.optimizer, 
                                    lr_lambda = lambda epoch: (warmup_end_factor - warmup_start_factor) / warmup_total_iters * epoch + warmup_start_factor)
        main_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs,          # Decay for remaining 70 epochs
            eta_min=min_lr       # Minimum LR
        )

        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[5]     # Switch at epoch 5
        )
        
        # self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=5, T_mult=2)
        # self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
        #     self.optimizer, T_max=num_epochs, eta_min=1e-6
        # )
        # Initialize domain history
        self.training_history['finetune'][domain_name] = {
            'epochs': [],
            'train_loss': [],
            'time_loss': [],
            'type_loss': [],
            'forecast_loss': [],
            'variance_loss': [],
            'dev_loss': [],
            'dev_time_loss': [],
            'dev_type_loss': [],
            'dev_forecast_loss': [],
            'dev_variance_loss': [],
            'dev_accuracy': [],
            'dev_time_rmse': [],
            'learning_rate': [],
            'time_per_epoch': []
        }
        
        best_dev_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            train_loss, time_loss, type_loss, forecast_loss, variance_loss = self.finetune_epoch(domain_name, batch_size)
            self.scheduler.step()
            
            # Evaluate
            dev_metrics = self.evaluate([domain_name], 'dev', batch_size)
            epoch_time = time.time() - epoch_start
            
            # Track
            hist = self.training_history['finetune'][domain_name]
            hist['epochs'].append(epoch)
            hist['train_loss'].append(train_loss)
            hist['time_loss'].append(time_loss)
            hist['type_loss'].append(type_loss)
            hist['forecast_loss'].append(forecast_loss)
            hist['variance_loss'].append(variance_loss)
            hist['dev_loss'].append(dev_metrics['loss'])
            hist['dev_time_loss'].append(dev_metrics['surf_loss'])
            hist['dev_type_loss'].append(dev_metrics['type_loss'])
            hist['dev_forecast_loss'].append(dev_metrics['time_rmse']**2)
            hist['dev_variance_loss'].append(dev_metrics['variance_loss'])
            # hist['dev_time_loss'].append(dev_metrics['surf_loss'])
            # hist['dev_type_loss'].append(dev_metrics['type_loss'])
            # hist['dev_forecast_loss'].append(dev_metrics['dev_forecast_loss'])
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
            
            if patience_counter >= patience and epoch >= early_stopping_min_epochs and perform_early_stopping:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        self.logger.info(f"\nFine-tuning completed. Best dev loss: {best_dev_loss:.6f}")

        with open(os.path.join(self.config['results_dir'], f"finetune_logs_{domain_name}.json"), "w") as f:
            json.dump(self.training_history['finetune'][domain_name], f, indent=2, default=str)
        
        return self.training_history['finetune'][domain_name]


    def log_metrics(self, phase: str, domain: str, epoch: int, batch: int, metrics: dict):
        """Log metrics to CSV"""
        with open(self.metrics_log, 'a') as f:
            f.write(f"{phase},{domain},{epoch},{batch},"
                   f"{metrics.get('train_loss', 'N/A')},"
                   f"{metrics.get('time_loss', 'N/A')},"
                   f"{metrics.get('type_loss', 'N/A')},"
                   f"{metrics.get('forecast_loss', 'N/A')},"
                   f"{metrics.get('dev_loss', 'N/A')},"
                   f"{metrics.get('dev_accuracy', 'N/A')},"
                   f"{metrics.get('time_rmse', 'N/A')},"
                   f"{metrics.get('type_accuracy', 'N/A')},"
                   f"{metrics.get('dev_variance_loss', 'N/A')},"
                   f"{metrics.get('dev_forecast_loss', 'N/A')},"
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
        variances_losses = []
        mae_losses = []

        num_time_losses = []
        num_type_losses = []
        num_type_accuracies = []
        num_forecast_losses = []
        num_variance_losses = []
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
                

                type_logits, intensity, slopes = self.model(
                event_times.unsqueeze(-1), inter_event_times.unsqueeze(-1), event_types, causal_mask, eos_mask_positions
                )

                intensity = intensity.squeeze(-1).clamp(min=self.epsilon)
                slopes = slopes.squeeze(-1)

                # Compute loss
                if self.config.get('lambda_func_form', 'linear') == 'linear':
                    # Compute losses
                    if loss_type == 'matching':
                        time_loss, num_time_events = self.compute_stabilized_matching_loss_linear(
                            intensity, slopes, event_times, lengths, T_obs, return_num_points=True
                        )
                    else:
                        time_loss, num_time_events = self.compute_stabilized_mle_loss_linear(
                            intensity, slopes, event_times, lengths, T_obs, return_num_points=True
                        )
                elif self.config.get('lambda_func_form', 'linear') == 'exp':
                    # Compute losses
                    if loss_type == 'matching':
                        time_loss, num_time_events = self.compute_stabilized_matching_loss_exp(
                            intensity, event_times, lengths, T_obs, return_num_points=True
                        )
                    else:
                        time_loss, num_time_events = self.compute_stabilized_mle_loss_exp(
                            intensity, event_times, lengths, T_obs, return_num_points=True
                        )

                type_loss, type_accuracy, num_type_events = self.compute_type_loss(
                    type_logits[:, :-1], event_types[:, 1:], self.model.type_embedding.weight, lengths, return_type_accuracy=True, return_num_points=True
                )
                variance_loss, num_variance_events = self.compute_variance_loss(
                    intensity, event_times, (1-eos_mask_positions[:, 1:]).float(),
                    alphas=slopes if self.config.get('lambda_func_form', 'linear') == 'linear' else None,
                    return_num_points=True
                )

                if self.config.get('lambda_func_form', 'linear') == 'linear':
                    if loss_type == 'matching':
                        forecast_loss, mae_loss, num_forecast_events = self.compute_matching_forecasting_loss_linear(
                            intensity[:, :-1], slopes[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float(), return_num_points=True, return_mae=True
                        )
                    else:
                        forecast_loss, mae_loss, num_forecast_events = self.compute_mle_forecasting_loss_linear(
                            intensity[:, :-1], slopes[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float(), return_num_points=True, return_mae=True
                        )
                elif self.config.get('lambda_func_form', 'linear') == 'exp':
                    forecast_loss, mae_loss, num_forecast_events = self.compute_mle_forecasting_loss_exp(
                            intensity[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float(), return_num_points=True, return_mae=True
                        )

                total_loss = time_loss + self.config.get("forecast_loss_weight", 1.0) * forecast_loss + self.config.get("type_loss_weight", 1.0) * type_loss

                forecast_losses.append(forecast_loss.item() * num_forecast_events)
                type_accuracies.append(type_accuracy.item() * num_type_events)
                time_losses.append(time_loss.item() * num_time_events)
                mae_losses.append(mae_loss.item() * num_forecast_events)
                type_losses.append(type_loss.item() * num_type_events)
                variances_losses.append(variance_loss.item() * num_variance_events)

                num_time_losses.append(num_time_events)
                num_type_accuracies.append(num_type_events)
                num_forecast_losses.append(num_forecast_events)
                num_type_losses.append(num_type_events)
                num_variance_losses.append(num_variance_events)
                num_batches += 1
                
                tqdm.set_postfix(pbar, {
                    'dev_total_loss': total_loss.item(),
                    'dev_time_loss': time_loss.item(),
                    'dev_type_loss': type_loss.item(),
                    'dev_forecast_loss': forecast_loss.item(),
                    'dev_variance_loss': variance_loss.item(),
                    'dev_mae_loss': mae_loss.item(),
                })
        
        # avg_loss = np.mean(total_losses) if total_losses else 0.0
        # avg_time_loss = np.mean(time_losses) if time_losses else 0.0
        # avg_type_accuracy = np.mean(type_accuracies) if type_accuracies else 0.0
        # avg_forecast_loss = np.mean(forecast_losses) if forecast_losses else 0.0
        avg_time_loss = np.sum(time_losses) / max(np.sum(num_time_losses), 1)
        avg_type_loss = np.sum(type_losses) / max(np.sum(num_type_losses), 1)
        avg_type_accuracy = np.sum(type_accuracies) / max(np.sum(num_type_accuracies), 1)
        avg_rmse = np.sqrt(np.sum(forecast_losses) / max(np.sum(num_forecast_losses), 1))
        avg_mae_loss = np.sum(mae_losses) / max(np.sum(num_forecast_losses), 1)
        avg_variance_loss = np.sum(variances_losses) / max(np.sum(num_variance_losses), 1)
        if not np.isfinite(avg_variance_loss):
            avg_variance_loss = 0.0
        avg_loss = avg_time_loss + self.config.get("forecast_loss_weight", 1.0) * avg_rmse ** 2 + self.config.get("type_loss_weight", 1.0) * avg_type_loss + self.config.get("variance_loss_weight", 1.0) * avg_variance_loss
        return {
            'loss': avg_loss,
            'surf_loss': avg_time_loss,
            'type_loss': avg_type_loss,
            'variance_loss': avg_variance_loss,
            'time_rmse': avg_rmse,
            'time_mae': avg_mae_loss,
            'type_accuracy': avg_type_accuracy,
            'num_predictions': len(all_data)
        }
    

    def record_one_training_batch_memory(self, batch_size: int = 32):
        self.model.train()

        self.optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=self.config['pretrain_lr'],
            weight_decay=self.config.get('weight_decay', 1e-4)
        )
        
        combined_data = self.loader.get_combined_data('train')
        indices = np.random.permutation(len(combined_data))
        
        loss_type = self.config.get('loss_type', 'mle')

        # create causal mask
        causal_mask = torch.triu(torch.ones((self.loader.max_seq_length +1, self.loader.max_seq_length +1), device=self.device), diagonal=1).bool()

        batch_indices = indices[0:batch_size]
        
        batch_data = self.loader.create_masked_batch(
            combined_data, batch_indices, self.device, 0.0
        )
        
        if batch_data is None:
            return

        event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, mask_positions, eos_mask_positions = batch_data

        if mask_positions is None and eos_mask_positions is None:
            src_key_padding_mask = None
        elif mask_positions is not None and eos_mask_positions is None:
            src_key_padding_mask = mask_positions
        elif mask_positions is None and eos_mask_positions is not None:
            src_key_padding_mask = eos_mask_positions
        else:
            src_key_padding_mask = mask_positions * eos_mask_positions
       
        self.optimizer.zero_grad(set_to_none=True)
        
        # Forward
        type_logits, intensity, slopes = self.model(
            event_times.unsqueeze(-1), inter_event_times.unsqueeze(-1), event_types, causal_mask, src_key_padding_mask
        )

        
        intensity = intensity.clamp(min=self.epsilon).squeeze(-1)
        slopes = slopes.squeeze(-1)

        if self.config.get('lambda_func_form', 'linear') == 'linear':
            
            if loss_type == 'matching':
                time_loss = self.compute_stabilized_matching_loss_linear(
                    intensity, slopes, event_times, lengths, T_obs
                )
            else:
                time_loss = self.compute_stabilized_mle_loss_linear(
                    intensity, slopes, event_times, lengths, T_obs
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
                    intensity[:, :-1], slopes[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
                )
            else:
                forecast_loss = self.compute_mle_forecasting_loss_linear(
                    intensity[:, :-1], slopes[:, :-1], event_times[:, 1:], (1 - eos_mask_positions[:, 1:]).float()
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
        combined_loss = time_loss + forecast_weight * forecast_loss + type_weight * type_loss
        # Check for NaN
        if torch.isnan(combined_loss) or torch.isinf(combined_loss):
            if torch.isnan(time_loss) or torch.isinf(time_loss):
                self.logger.warning(f"NaN/Inf time loss detected, skipping")
            if torch.isnan(type_loss) or torch.isinf(type_loss):
                self.logger.warning(f"NaN/Inf type loss detected, skipping")
            if torch.isnan(forecast_loss) or torch.isinf(forecast_loss):
                self.logger.warning(f"NaN/Inf forecast loss detected, skipping")
            # self.logger.warning(f"NaN/Inf loss detected in, skipping")
            print("Losses:", time_loss.item(), type_loss.item(), forecast_loss.item())
            return 
        
        # Backward
        combined_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return torch.cuda.max_memory_allocated(self.device)