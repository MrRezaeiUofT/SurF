from .model import (SurFModel, moe_mle_loss, moe_matching_loss, moe_integral,
                    amortized_nll_loss, amortized_matching_loss,
                    csb_cumulative_intensity, csb_intensity)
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
from .data import MultiDomainTPPDataLoader, EventSequence
from tqdm import tqdm
from typing import Tuple, List, Dict, Any, Optional


class SurFTrainer():
    def __init__(self, model: SurFModel, loader: MultiDomainTPPDataLoader, device: str, config: dict,
                 setup_logging: bool = True, weight_init: str = 'kaiming'):
        self.model = model.to(device)
        self.loader = loader
        self.config = config
        self.device = device
        self.epsilon = config.get('epsilon', 1e-4)
        self.leave_one_out = bool(config.get('leave_one_out', False))
        self.leave_one_out_train_type_mask_prob = float(
            config.get('leave_one_out_train_type_mask_prob', 0.5)
        )

        self.results_dir = config['results_dir']
        os.makedirs(self.results_dir, exist_ok=True)

        self._val_split = 'train' if config.get('train_only_validation') else 'dev'
        self._val_metrics_label = 'Val(train)' if config.get('train_only_validation') else 'Dev'

        # Scheduled sampling: anneal from 0 to max_prob over training to bridge teacher-forcing gap
        self.scheduled_sampling_prob = 0.0
        self.scheduled_sampling_max = config.get('scheduled_sampling_max', 0.3)

        # Matching regularizer beta for hybrid loss (paper Eq. 14)
        self.matching_beta_init = float(config.get('matching_loss_beta', 0.1))
        self.matching_beta = self.matching_beta_init
        self.matching_loss_anneal = bool(config.get('matching_loss_anneal', True))

        # Loss weights are phase-specific.
        self.time_loss_weight = float(config.get('pretrain_time_loss_weight', 1.0))
        self.forecast_loss_weight = float(config.get('pretrain_forecast_loss_weight', 0.0))
        self.type_loss_weight = float(config.get('pretrain_type_loss_weight', 1.0))
        self.variance_loss_weight = float(config.get('variance_loss_weight', 0.0))

        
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
                'dev_time_rmse_sq': [],
                'dev_variance_loss': [],
                'dev_total_loss': []
            },
            'finetune': {}
        }
        
        if setup_logging:
            self.setup_logging()

        # Compute log1p time statistics from training data for proper standardisation.
        # Without this, normalize_times just does log1p with mean=0/std=1, which hurts
        # cross-dataset pretraining (taxi~minutes, earthquake~days, retweet~seconds).
        self._set_time_statistics()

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

    # ─────────────────────────────────────────────────────────────
    # Time statistics for normalization
    # ─────────────────────────────────────────────────────────────
    def _set_time_statistics(self):
        """Compute log1p(time) mean/std from training data and store in model buffers.

        When ``pretrain_domain_balanced`` is enabled (default), each domain
        contributes at most ``_TIME_STATS_CAP`` events so that large domains
        (retweet, amazon) don't dominate the global mean/std.

        Also logs per-domain raw inter-arrival statistics so that time-scale
        anomalies (wrong units, unexpected magnitudes) are immediately visible.
        """
        _TIME_STATS_CAP = 50_000
        balanced = self.config.get('pretrain_domain_balanced', True)

        all_abs = []
        all_inter = []
        for domain_name in self.loader.domain_data:
            domain_seqs = self.loader.get_domain_data(domain_name, 'train')
            d_abs, d_inter = [], []
            for seq in domain_seqs:
                d_abs.extend(seq.times)
                d_inter.extend(seq.inter_times)
            if not d_inter:
                continue

            d_t = torch.tensor(d_inter, dtype=torch.float32)
            self.logger.info(
                f"  {domain_name:>15s}: n_events={len(d_inter):>8d}, "
                f"inter-arrival  median={d_t.median().item():.4f}  "
                f"mean={d_t.mean().item():.4f}  max={d_t.max().item():.4f}"
            )

            if balanced and len(d_inter) > _TIME_STATS_CAP:
                idx = np.random.choice(len(d_inter), _TIME_STATS_CAP, replace=False)
                d_abs = [d_abs[i] for i in idx]
                d_inter = [d_inter[i] for i in idx]

            all_abs.extend(d_abs)
            all_inter.extend(d_inter)

        if not all_abs:
            return
        abs_t = torch.tensor(all_abs, dtype=torch.float32)
        inter_t = torch.tensor(all_inter, dtype=torch.float32)
        self.model.set_time_statistics(abs_t, inter_t)

        self.logger.info(
            f"Global time stats (log1p): abs mean={self.model.abs_time_mean.item():.4f}, "
            f"std={self.model.abs_time_std.item():.4f} | "
            f"inter mean={self.model.inter_time_mean.item():.4f}, "
            f"std={self.model.inter_time_std.item():.4f}"
        )

    # ─────────────────────────────────────────────────────────────
    # MoE-specific loss helpers
    # ─────────────────────────────────────────────────────────────

    def _compute_moe_time_loss(self, weights: torch.Tensor, rates: torch.Tensor,
                               inter_event_times: torch.Tensor, event_times: torch.Tensor,
                               lengths: torch.Tensor, T_obs,
                               loss_type: str, return_num_points: bool = False):
        """MoE temporal loss: builds mask and T_remaining then calls moe_mle_loss or moe_matching_loss."""
        batch_size, max_len = event_times.shape
        device = event_times.device

        pred_weights = weights[:, :-1, :]   # (batch, N-1, J)
        pred_rates = rates[:, :-1, :]       # (batch, N-1, J)
        target_tau = inter_event_times[:, 1:].clamp(min=self.epsilon)  # (batch, N-1)

        # Valid where we have both event at j and j+1: j+1 < lengths -> j < lengths-1
        N = max_len - 1
        mask = (torch.arange(N, device=device)[None, :] < (lengths - 1).clamp(min=0)[:, None]).float()

        last_idx = (lengths - 1).clamp(min=0)
        batch_arange = torch.arange(batch_size, device=device)

        # T_obs can be float or tensor
        if isinstance(T_obs, (int, float)):
            T_remaining = T_obs - event_times[batch_arange, lengths]
        else:
            T_remaining = T_obs - event_times[batch_arange, lengths]
        T_remaining = T_remaining.clamp(min=0.0)

        weights_last = weights[batch_arange, last_idx, :]
        rates_last = rates[batch_arange, last_idx, :]

        if loss_type == 'matching':
            time_loss = moe_matching_loss(
                pred_weights, pred_rates, target_tau, mask, T_remaining, weights_last, rates_last
            )
        else:
            time_loss = moe_mle_loss(
                pred_weights, pred_rates, target_tau, mask, T_remaining, weights_last, rates_last
            )

        num_events = mask.sum().item()
        if return_num_points:
            return time_loss, max(int(num_events), 1)
        return time_loss

    def _compute_amortized_time_loss(
        self, head_out, rates_or_none, inter_event_times: torch.Tensor,
        event_times: torch.Tensor, lengths: torch.Tensor, T_obs,
        loss_type: str, return_num_points: bool = False,
    ):
        """Unified amortized time loss for CSB / GLQ variants (and hybrid for MoE).

        Uses amortized_nll_loss and amortized_matching_loss with Lambda/lambda
        computed via model.compute_cumulative_and_intensity.
        """
        variant = self.model.intensity_variant
        batch_size, max_len = event_times.shape
        device = event_times.device
        eps = self.epsilon

        N = max_len - 1
        mask = (torch.arange(N, device=device)[None, :] < (lengths - 1).clamp(min=0)[:, None]).float()
        target_tau = inter_event_times[:, 1:].clamp(min=eps)

        last_idx = (lengths - 1).clamp(min=0)
        batch_arange = torch.arange(batch_size, device=device)

        if isinstance(T_obs, (int, float)):
            T_remaining = T_obs - event_times[batch_arange, lengths]
        else:
            T_remaining = T_obs - event_times[batch_arange, lengths]
        T_remaining = T_remaining.clamp(min=0.0)

        # Shift: position j predicts interval to j+1
        if variant == 'csb':
            alpha, beta, delta = head_out
            pred_a, pred_b, pred_d = alpha[:, :-1, :], beta[:, :-1, :], delta[:, :-1, :]
            Lambda_vals = csb_cumulative_intensity(pred_a, pred_b, pred_d, target_tau)
            lambda_vals = csb_intensity(pred_a, pred_b, pred_d, target_tau)
            # Survival
            a_last = alpha[batch_arange, last_idx, :]
            b_last = beta[batch_arange, last_idx, :]
            d_last = delta[batch_arange, last_idx, :]
            Lambda_surv = csb_cumulative_intensity(
                a_last.unsqueeze(1), b_last.unsqueeze(1), d_last.unsqueeze(1),
                T_remaining.unsqueeze(1)).squeeze(1)
        elif variant == 'glq':
            h = head_out
            pred_h = h[:, :-1, :]
            type_ids = getattr(self.model, '_glq_type_ids', None)
            pred_type_ids = type_ids[:, :-1] if type_ids is not None else None
            Lambda_vals, lambda_vals = self.model.intensity_head.compute_cumulative_and_intensity(
                pred_h, target_tau, pred_type_ids)
            # Survival
            h_last = h[batch_arange, last_idx, :].unsqueeze(1)
            tid_last = type_ids[batch_arange, last_idx].unsqueeze(1) if type_ids is not None else None
            Lambda_surv, _ = self.model.intensity_head.compute_cumulative_and_intensity(
                h_last, T_remaining.unsqueeze(1), tid_last)
            Lambda_surv = Lambda_surv.squeeze(1)
        else:
            # MoE: delegate to existing function but handle hybrid here
            if loss_type == 'hybrid':
                weights, rates = head_out, rates_or_none
                pred_w = weights[:, :-1, :]
                pred_r = rates[:, :-1, :]
                w_last = weights[batch_arange, last_idx, :]
                r_last = rates[batch_arange, last_idx, :]
                mle = moe_mle_loss(pred_w, pred_r, target_tau, mask, T_remaining, w_last, r_last)
                match = moe_matching_loss(pred_w, pred_r, target_tau, mask, T_remaining, w_last, r_last)
                time_loss = mle + self.matching_beta * match
                num_events = mask.sum().item()
                if return_num_points:
                    return time_loss, max(int(num_events), 1)
                return time_loss
            else:
                return self._compute_moe_time_loss(
                    head_out, rates_or_none, inter_event_times, event_times,
                    lengths, T_obs, loss_type, return_num_points)

        # Compute losses using unified amortized interface
        nll = amortized_nll_loss(Lambda_vals, lambda_vals, mask, Lambda_surv)

        if loss_type == 'matching':
            time_loss = amortized_matching_loss(Lambda_vals, mask, Lambda_surv)
        elif loss_type == 'hybrid':
            match = amortized_matching_loss(Lambda_vals, mask, Lambda_surv)
            time_loss = nll + self.matching_beta * match
        else:
            time_loss = nll

        num_events = mask.sum().item()
        if return_num_points:
            return time_loss, max(int(num_events), 1)
        return time_loss

    def _compute_amortized_forecast_loss(
        self, head_out, rates_or_none, event_times: torch.Tensor,
        eos_mask: torch.Tensor, return_num_points: bool = False,
        return_mae: bool = False,
    ):
        """One-step forecast loss for CSB / GLQ variants via deterministic Newton solve."""
        variant = self.model.intensity_variant
        device = event_times.device
        eps = self.epsilon

        if variant == 'moe' or variant not in ('csb', 'glq'):
            return self._compute_moe_forecast_loss(
                head_out, rates_or_none, event_times, eos_mask,
                return_num_points=return_num_points, return_mae=return_mae)

        batch_size = event_times.shape[0]

        if variant == 'csb':
            alpha, beta, delta = head_out
            pred_a = alpha[:, :-1, :]
            pred_b = beta[:, :-1, :]
            pred_d = delta[:, :-1, :]
            N_pred = pred_a.shape[1]
            z = torch.ones(batch_size, N_pred, device=device)
            lam_0 = csb_intensity(
                pred_a, pred_b, pred_d, torch.zeros(batch_size, N_pred, device=device))
            dt = z / lam_0.clamp(min=eps)
            gt_dt = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=eps)
            max_dt = gt_dt.max().item() * 10.0
            for _ in range(8):
                dt = dt.clamp(min=eps, max=max_dt)
                Lambda = csb_cumulative_intensity(pred_a, pred_b, pred_d, dt)
                lam = csb_intensity(pred_a, pred_b, pred_d, dt)
                dt = (dt - (Lambda - z) / lam.clamp(min=eps)).clamp(min=eps, max=max_dt)
        else:
            h = head_out[:, :-1, :]
            N_pred = h.shape[1]
            z = torch.ones(batch_size, N_pred, device=device)
            type_ids = getattr(self.model, '_glq_type_ids', None)
            pred_tids = type_ids[:, :-1] if type_ids is not None else None
            lam_0 = self.model.intensity_head._eval_intensity(
                h, torch.zeros(batch_size, N_pred, device=device), pred_tids)
            dt = z / lam_0.clamp(min=eps)
            gt_dt = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=eps)
            max_dt = gt_dt.max().item() * 10.0
            for _ in range(8):
                dt = dt.clamp(min=eps, max=max_dt)
                Lambda, lam = self.model.intensity_head.compute_cumulative_and_intensity(
                    h, dt, pred_tids)
                dt = (dt - (Lambda - z) / lam.clamp(min=eps)).clamp(min=eps, max=max_dt)

        target_dt = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=eps)
        valid_mask = (~eos_mask[:, 1:]).float()
        num_valid = valid_mask[:, 1:].sum().clamp(min=1.0)
        raw_error = (dt - target_dt).clamp(-max_dt, max_dt)[:, 1:]
        mse_loss = ((raw_error ** 2) * valid_mask[:, 1:]).sum() / num_valid

        if return_mae:
            mae_loss = (raw_error.abs() * valid_mask[:, 1:]).sum() / num_valid
            if return_num_points:
                return mse_loss, mae_loss, num_valid.item()
            return mse_loss, mae_loss
        if return_num_points:
            return mse_loss, num_valid.item()
        return mse_loss

    def _compute_amortized_variance_loss(
        self, head_out, rates_or_none, inter_event_times: torch.Tensor,
        mask: torch.Tensor, return_num_points: bool = False,
    ) -> torch.Tensor:
        """Variance regularizer for CSB/GLQ: log-deviation of Lambda from 1."""
        variant = self.model.intensity_variant
        eps = self.epsilon
        tau = inter_event_times[:, 1:].clamp(min=eps)

        if variant == 'csb':
            alpha, beta, delta = head_out
            pred_a, pred_b, pred_d = alpha[:, :-1, :], beta[:, :-1, :], delta[:, :-1, :]
            delta_z = csb_cumulative_intensity(pred_a, pred_b, pred_d, tau)
        elif variant == 'glq':
            h = head_out[:, :-1, :]
            type_ids = getattr(self.model, '_glq_type_ids', None)
            pred_tids = type_ids[:, :-1] if type_ids is not None else None
            delta_z, _ = self.model.intensity_head.compute_cumulative_and_intensity(
                h, tau, pred_tids)
        else:
            return self._compute_moe_variance_loss(
                head_out, rates_or_none, inter_event_times, mask, return_num_points)

        safe_delta = delta_z.clamp(min=1e-6, max=1e6)
        loss_per_interval = torch.square(torch.log(safe_delta))
        num_valid = mask.sum().clamp(min=1)
        loss = (loss_per_interval * mask).sum() / num_valid
        if return_num_points:
            return loss, num_valid.item()
        return loss

    def _compute_moe_forecast_loss(self, weights: torch.Tensor, rates: torch.Tensor,
                                   event_times: torch.Tensor, eos_mask: torch.Tensor,
                                   return_num_points: bool = False, return_mae: bool = False):
        """One-step forecast loss for MoE intensity via deterministic Newton solve."""
        device = event_times.device
        eps = self.epsilon

        w = weights[:, :-1, :]
        g = rates[:, :-1, :]
        batch_size, N_pred, _ = w.shape

        z = torch.ones(batch_size, N_pred, device=device)
        lambda_0 = w.sum(dim=-1)
        dt = z / lambda_0.clamp(min=eps)

        target_dt = (event_times[:, 1:] - event_times[:, :-1]).clamp(min=eps)
        max_dt = target_dt.max().item() * 10.0

        for _ in range(8):
            dt = dt.clamp(min=eps, max=max_dt)
            dt_exp = dt.unsqueeze(-1)
            exp_term = torch.exp(-g * dt_exp)
            F_val = ((w / g) * (1.0 - exp_term)).sum(dim=-1)
            F_prime = (w * exp_term).sum(dim=-1)
            dt = (dt - (F_val - z) / F_prime.clamp(min=eps)).clamp(min=eps, max=max_dt)

        valid_mask = (~eos_mask[:, 1:]).float()
        num_valid = valid_mask[:, 1:].sum().clamp(min=1.0)
        raw_error = (dt - target_dt).clamp(-max_dt, max_dt)[:, 1:]
        mse_loss = ((raw_error ** 2) * valid_mask[:, 1:]).sum() / num_valid

        if return_mae:
            mae_loss = (raw_error.abs() * valid_mask[:, 1:]).sum() / num_valid
            if return_num_points:
                return mse_loss, mae_loss, num_valid.item()
            return mse_loss, mae_loss
        if return_num_points:
            return mse_loss, num_valid.item()
        return mse_loss

    def _compute_moe_variance_loss(self, weights: torch.Tensor, rates: torch.Tensor,
                                   inter_event_times: torch.Tensor, mask: torch.Tensor,
                                   return_num_points: bool = False) -> torch.Tensor:
        """Variance regularization for MoE: penalizes log-deviation of integrated intensity from 1.
        
        Δz_i = Σ_j (w_j/γ_j)(1 - exp(-γ_j·τ_i)) should be ≈ 1 by TRT.
        Loss = Σ_i [log(Δz_i)]²  (drives Δz toward 1).
        """
        # Use positions [0..N-2] predicting intervals [1..N-1]
        pred_w = weights[:, :-1, :]                            # (batch, N-1, J)
        pred_g = rates[:, :-1, :]                              # (batch, N-1, J)
        tau = inter_event_times[:, 1:].clamp(min=self.epsilon) # (batch, N-1)

        delta_z = moe_integral(pred_w, pred_g, tau)            # (batch, N-1)
        safe_delta = delta_z.clamp(min=1e-6, max=1e6)
        loss_per_interval = torch.square(torch.log(safe_delta))

        num_valid = mask.sum().clamp(min=1)
        loss = (loss_per_interval * mask).sum() / num_valid

        if return_num_points:
            return loss, num_valid.item()
        return loss

    def compute_type_loss(self, type_outputs: torch.Tensor, true_types: torch.Tensor, lengths: torch.Tensor,
                          return_type_accuracy: bool = False, return_num_points: bool = False,
                          valid_type_ids: Optional[List[int]] = None,
                          label_smoothing: float = 0.0) -> torch.Tensor:
        """When valid_type_ids is provided (domain-specific fine-tuning), the cross-entropy loss is
        restricted to the domain's valid type indices by masking all other logits to -inf.
        This prevents gradient noise from irrelevant classes corrupting pre-trained representations.
        Type accuracy is also computed only over positions where true_types is in valid_type_ids.

        Predictions for accuracy must use the same masked logits as the loss; otherwise argmax
        over the full global vocabulary can pick an out-of-domain type and deflate reported accuracy
        (and mismatch inference, which masks invalid types).

        Logits come from ``_forward_and_loss``, which conditions the type head on **ground-truth**
        next τ (teacher forcing). For accuracy with **predicted** Δt, use ``evaluate_one_step_benchmark``.
        """
        batch_size, max_len, _ = type_outputs.shape
        num_types = self.model.type_classifier.out_features
        type_logits = self.model.type_classifier(type_outputs)

        # Mask non-domain logits to -inf so the loss gradient only flows through valid types.
        if valid_type_ids is not None:
            logits_for_loss = torch.full_like(type_logits, float('-inf'))
            logits_for_loss[..., valid_type_ids] = type_logits[..., valid_type_ids]
        else:
            logits_for_loss = type_logits

        ce_kw = {'ignore_index': 0}
        # Label smoothing distributes mass over all classes; combined with -inf masking for
        # valid_type_ids it can behave oddly. Apply smoothing only for full-vocab loss (pretrain).
        if label_smoothing and label_smoothing > 0.0 and valid_type_ids is None:
            ce_kw['label_smoothing'] = float(label_smoothing)

        type_loss = F.cross_entropy(
            logits_for_loss.reshape(-1, num_types), true_types.reshape(-1),
            **ce_kw)

        # Match loss: argmax only over logits the model is trained on (domain-masked when finetuning).
        type_preds = logits_for_loss.argmax(dim=-1)
        device = type_outputs.device
        event_mask = (torch.arange(max_len, device=device)[None, :] < lengths[:, None]).float()
        if valid_type_ids is not None:
            # Only count positions where true type is in domain's class set
            valid_tensor = torch.tensor(valid_type_ids, device=device, dtype=true_types.dtype)
            type_in_domain = (true_types.unsqueeze(-1) == valid_tensor).any(dim=-1).float()
            domain_mask = event_mask * type_in_domain
            n_domain = domain_mask.sum().clamp(min=1.0)
            type_accuracy = ((type_preds == true_types).float() * domain_mask).sum() / n_domain
            n_points = max(int(domain_mask.sum().item()), 1)
        else:
            type_accuracy = ((type_preds == true_types).float() * event_mask).sum() / lengths.sum().clamp(min=1.0)
            n_points = max(int(lengths.sum().item()), 1)

        if return_num_points:
            if return_type_accuracy:
                return type_loss, type_accuracy, n_points
            return type_loss, n_points
        else:
            if return_type_accuracy:
                return type_loss, type_accuracy
            return type_loss

    # ─────────────────────────────────────────────────────────────
    # Unified forward + loss for a single batch (DRY helper)
    # ─────────────────────────────────────────────────────────────

    def _moe_newton_dt_padded(
        self,
        weights: torch.Tensor,
        rates: torch.Tensor,
        inter_event_times: torch.Tensor,
        max_forecast_dt: Optional[float] = None,
    ) -> torch.Tensor:
        """MoE inverse-CDF (z=1) estimate of next inter-arrival at each position; shape (B, L), last col 0."""
        epsilon = self.epsilon
        B, L, _ = inter_event_times.shape
        device = inter_event_times.device
        dtype = inter_event_times.dtype
        out = torch.zeros(B, L, device=device, dtype=dtype)
        if L < 2:
            return out
        w = weights[:, :-1, :].clamp(min=epsilon)
        g = rates[:, :-1, :].clamp(min=epsilon, max=1e2)
        N = L - 1
        if max_forecast_dt is None:
            valid = inter_event_times[:, 1:].flatten()
            valid = valid[valid > 0]
            if valid.numel() > 0:
                sorted_t = torch.sort(valid)[0]
                n = sorted_t.numel()
                idx = int(min(n - 1, n * 0.999))
                p999 = sorted_t[idx]
                mx = sorted_t[-1]
                max_forecast_dt = float(torch.maximum(p999 * 5.0, mx * 2.0).item())
            else:
                max_forecast_dt = 1e4
        z = torch.ones(B, N, device=device, dtype=dtype)
        initial_dt = z / w.sum(dim=-1).clamp(min=epsilon)
        dt = initial_dt.clone()
        for _ in range(8):
            dt = dt.clamp(min=epsilon, max=max_forecast_dt)
            exp_term = torch.exp(-g * dt.unsqueeze(-1))
            f_val = ((w / g) * (1.0 - exp_term)).sum(dim=-1)
            f_prime = (w * exp_term).sum(dim=-1)
            dt = dt - (f_val - z) / f_prime.clamp(min=epsilon)
        dt = dt.clamp(min=epsilon, max=max_forecast_dt)
        exp_final = torch.exp(-g * dt.unsqueeze(-1))
        f_final = ((w / g) * (1.0 - exp_final)).sum(dim=-1)
        not_converged = (f_final - z).abs() > 0.1
        dt = torch.where(
            not_converged,
            initial_dt.clamp(min=epsilon, max=max_forecast_dt),
            dt,
        )
        out[:, :-1] = dt
        return out

    def _amortized_newton_dt_padded(
        self,
        head_out,
        rates_or_none,
        inter_event_times: torch.Tensor,
        max_forecast_dt: Optional[float] = None,
    ) -> torch.Tensor:
        """Inverse-CDF Newton Δt with z=1 at each position; shape (B, L), last column 0.

        Same role as ``_moe_newton_dt_padded`` but for MoE / CSB / GLQ (amortized variants).
        """
        epsilon = self.epsilon
        model = self.model
        B, L, _ = inter_event_times.shape
        device = inter_event_times.device
        dtype = inter_event_times.dtype
        out = torch.zeros(B, L, device=device, dtype=dtype)
        if L < 2:
            return out
        N = L - 1
        if max_forecast_dt is None:
            valid = inter_event_times[:, 1:].flatten()
            valid = valid[valid > 0]
            if valid.numel() > 0:
                sorted_t = torch.sort(valid)[0]
                n = sorted_t.numel()
                idx = int(min(n - 1, n * 0.999))
                p999 = sorted_t[idx]
                mx = sorted_t[-1]
                max_forecast_dt = float(torch.maximum(p999 * 5.0, mx * 2.0).item())
            else:
                max_forecast_dt = 1e4
        z = torch.ones(B, N, device=device, dtype=dtype)
        variant = model.intensity_variant

        if variant == 'moe':
            if rates_or_none is None:
                raise TypeError('MoE amortized Newton requires rates from encode()')
            w = head_out[:, :-1, :].clamp(min=epsilon)
            g = rates_or_none[:, :-1, :].clamp(min=epsilon, max=1e2)
            dt = model._newton_solve((w, g), z, max_forecast_dt)
        elif variant == 'csb':
            alpha, beta, delta = head_out
            head = (alpha[:, :-1, :], beta[:, :-1, :], delta[:, :-1, :])
            dt = model._newton_solve(head, z, max_forecast_dt)
        elif variant == 'glq':
            h_slice = head_out[:, :-1, :].contiguous()
            old_tid = getattr(model, '_glq_type_ids', None)
            if old_tid is not None:
                model._glq_type_ids = old_tid[:, :-1].contiguous()
            try:
                dt = model._newton_solve(h_slice, z, max_forecast_dt)
            finally:
                if old_tid is not None:
                    model._glq_type_ids = old_tid
        else:
            raise ValueError(f'_amortized_newton_dt_padded: unknown variant {variant!r}')

        out[:, :-1] = dt
        return out

    def _forward_and_loss(self, event_times, inter_event_times, event_types, lengths, T_obs,
                          causal_mask, src_key_padding_mask, eos_mask_positions,
                          return_num_points=False, return_mae=False, valid_type_ids: Optional[List[int]] = None):
        """Run forward pass and compute all losses for one batch.

        Uses the amortized intensity path (MoE / CSB / GLQ per intensity_variant).
        Returns dict with time_loss, type_loss, forecast_loss, variance_loss, combined_loss,
        and optionally num_* counts and mae_loss.
        
        Supports scheduled sampling: with probability scheduled_sampling_prob, some
        ground-truth types in the input are replaced by model predictions, bridging
        the train-test gap for autoregressive forecasting.

        MoE: type logits use encode + predict_types. Optional ``type_tau_predicted_mix_prob``
        (config) mixes in Newton-predicted inter-arrival instead of ground-truth τ for the
        type branch during training, narrowing the train–eval gap vs. one-step benchmark.
        """
        loss_type = self.config.get('loss_type', 'mle')
        forecast_weight = float(
            getattr(self, 'forecast_loss_weight', self.config.get('pretrain_forecast_loss_weight', 0.0))
        )
        type_weight = float(
            getattr(self, 'type_loss_weight', self.config.get('pretrain_type_loss_weight', 1.0))
        )
        variance_weight = float(
            getattr(self, 'variance_loss_weight', self.config.get('variance_loss_weight', 0.0))
        )

        # Build target_tau for tau-conditioned type prediction:
        # position i predicts next-event, so target_tau[i] = inter_event_times[i+1]
        shifted_tau = torch.zeros_like(inter_event_times)
        shifted_tau[:, :-1] = inter_event_times[:, 1:]
        type_mask_prob = (
            self.leave_one_out_train_type_mask_prob
            if self.leave_one_out else 0.0
        )

        # Scheduled sampling: replace some ground-truth types with model predictions
        ss_prob = getattr(self, 'scheduled_sampling_prob', 0.0)
        input_types = event_types
        intensity_variant = self.model.intensity_variant

        if self.model.training and ss_prob > 0:
            with torch.no_grad():
                ti_ss, _, _ = self.model.encode(
                    event_times.unsqueeze(-1),
                    inter_event_times.unsqueeze(-1),
                    event_types,
                    causal_mask,
                    src_key_padding_mask,
                    type_mask_prob=type_mask_prob,
                    force_mask_types=self.leave_one_out,
                )
                type_logits_ss = self.model.predict_types(ti_ss, tau=shifted_tau.unsqueeze(-1))
                pred_types = self.model.type_classifier(type_logits_ss).argmax(dim=-1)
            pred_next_types = torch.zeros_like(event_types)
            pred_next_types[:, 1:] = pred_types[:, :-1]
            replace_mask = (torch.rand_like(event_types.float()) < ss_prob)
            replace_mask[:, 0] = False
            input_types = torch.where(replace_mask, pred_next_types, event_types)

        # Forward: amortized variants (MoE/CSB/GLQ) use encode.
        result = {}
        type_input, head_out, rates_or_none = self.model.encode(
            event_times.unsqueeze(-1),
            inter_event_times.unsqueeze(-1),
            input_types,
            causal_mask,
            src_key_padding_mask,
            type_mask_prob=type_mask_prob,
            force_mask_types=self.leave_one_out,
        )
        tau_for_type = shifted_tau
        mix_prob = float(self.config.get('type_tau_predicted_mix_prob', 0.0))
        if self.model.training and mix_prob > 0 and intensity_variant in ('moe', 'csb', 'glq'):
            pred_pad = self._amortized_newton_dt_padded(
                head_out, rates_or_none, inter_event_times)
            use_pred = torch.rand(event_times.shape[0], device=event_times.device) < mix_prob
            if use_pred.any():
                expand = use_pred.unsqueeze(-1).expand_as(shifted_tau)
                tau_for_type = torch.where(expand, pred_pad, shifted_tau)
        type_logits = self.model.predict_types(type_input, tau=tau_for_type.unsqueeze(-1))
        out_a, out_b = head_out, rates_or_none

        # ── Temporal loss ──
        # Unified amortized dispatch for all variants (MoE/CSB/GLQ).
        # For MoE with non-hybrid loss, this falls through to _compute_moe_time_loss
        if return_num_points:
            time_loss, n_time = self._compute_amortized_time_loss(
                out_a, out_b, inter_event_times, event_times, lengths, T_obs,
                loss_type, return_num_points=True)
            result['num_time'] = n_time
        else:
            time_loss = self._compute_amortized_time_loss(
                out_a, out_b, inter_event_times, event_times, lengths, T_obs, loss_type)

        # Forecast loss
        if return_mae:
            if return_num_points:
                forecast_loss, mae_loss, n_fc = self._compute_amortized_forecast_loss(
                    out_a, out_b, event_times, eos_mask_positions,
                    return_num_points=True, return_mae=True)
                result['num_forecast'] = n_fc
            else:
                forecast_loss, mae_loss = self._compute_amortized_forecast_loss(
                    out_a, out_b, event_times, eos_mask_positions, return_mae=True)
            result['mae_loss'] = mae_loss
        else:
            if return_num_points:
                forecast_loss, n_fc = self._compute_amortized_forecast_loss(
                    out_a, out_b, event_times, eos_mask_positions, return_num_points=True)
                result['num_forecast'] = n_fc
            else:
                forecast_loss = self._compute_amortized_forecast_loss(
                    out_a, out_b, event_times, eos_mask_positions)
        forecast_loss_display = torch.sqrt(forecast_loss.clamp(min=0))

        # Variance loss
        var_mask = (~eos_mask_positions[:, 1:]).float()
        if return_num_points:
            variance_loss, n_var = self._compute_amortized_variance_loss(
                out_a, out_b, inter_event_times, var_mask, return_num_points=True)
            result['num_variance'] = n_var
        else:
            variance_loss = self._compute_amortized_variance_loss(
                out_a, out_b, inter_event_times, var_mask)

        # ── Type loss ──
        ls = float(self.config.get('type_label_smoothing', 0.0))
        if return_num_points:
            type_loss, type_accuracy, n_type = self.compute_type_loss(
                type_logits[:, :-1], event_types[:, 1:], lengths,
                return_type_accuracy=True, return_num_points=True, valid_type_ids=valid_type_ids,
                label_smoothing=ls)
            result['num_type'] = n_type
        else:
            type_loss, type_accuracy = self.compute_type_loss(
                type_logits[:, :-1], event_types[:, 1:], lengths,
                return_type_accuracy=True, valid_type_ids=valid_type_ids,
                label_smoothing=ls)

        # ── Combined ──
        variance_for_total = variance_loss if torch.isfinite(variance_loss).item() else torch.tensor(0.0, device=variance_loss.device)
        time_weight = float(
            getattr(self, 'time_loss_weight', self.config.get('pretrain_time_loss_weight', 1.0))
        )
        combined_loss = (
            time_weight * time_loss
            + forecast_weight * forecast_loss_display
            + type_weight * type_loss
            + variance_weight * variance_for_total
        )

        result.update({
            'time_loss': time_loss,
            'type_loss': type_loss,
            'forecast_loss': forecast_loss_display,
            'variance_loss': variance_loss,
            'combined_loss': combined_loss,
            'type_accuracy': type_accuracy,
        })
        if 'mae_loss' not in result:
            result['mae_loss'] = torch.tensor(0.0, device=self.device)

        return result

    # ─────────────────────────────────────────────────────────────
    # Pre-training
    # ─────────────────────────────────────────────────────────────
    
    def pretrain_epoch(self, batch_size: int, mask_prob: float = 0.15):
        self.model.train()
        
        if self.config.get('pretrain_domain_balanced', True):
            combined_data = self.loader.get_balanced_combined_data('train')
        else:
            combined_data = self.loader.get_combined_data('train')
        indices = np.random.permutation(len(combined_data))
        
        total_time_loss = 0.0
        total_type_loss = 0.0
        total_forecast_loss = 0.0
        total_variance_loss = 0.0
        total_combined_loss = 0.0
        num_batches = 0

        pbar = tqdm(range(0, len(combined_data), batch_size), desc="Pre-training Batches")
        for i in pbar:
            batch_indices = indices[i:i+batch_size]
            
            batch_data = self.loader.create_masked_batch(
                combined_data, batch_indices, self.device, mask_prob
            )
            if batch_data is None:
                continue

            event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, mask_positions, eos_mask_positions = batch_data

            # Build causal mask from the actual batch sequence length (now batch-local,
            # not the global max) so we only pay O(L²) for the sequences in this batch.
            seq_len = event_times.shape[1]
            causal_mask = torch.triu(torch.ones((seq_len, seq_len), device=self.device), diagonal=1).bool()

            if mask_positions is None and eos_mask_positions is None:
                src_key_padding_mask = None
            elif mask_positions is not None and eos_mask_positions is None:
                src_key_padding_mask = mask_positions
            elif mask_positions is None and eos_mask_positions is not None:
                src_key_padding_mask = eos_mask_positions
            else:
                src_key_padding_mask = torch.logical_or(mask_positions, eos_mask_positions)

            self.optimizer.zero_grad(set_to_none=True)
            
            result = self._forward_and_loss(
                event_times, inter_event_times, event_types, lengths, T_obs,
                causal_mask, src_key_padding_mask, eos_mask_positions)

            combined_loss = result['combined_loss']
            time_loss = result['time_loss']
            type_loss = result['type_loss']
            forecast_loss = result['forecast_loss']
            variance_loss = result['variance_loss']

            if torch.isnan(combined_loss) or torch.isinf(combined_loss):
                if torch.isnan(time_loss) or torch.isinf(time_loss):
                    self.logger.warning(f"NaN/Inf time loss in batch {num_batches}, skipping")
                if torch.isnan(type_loss) or torch.isinf(type_loss):
                    self.logger.warning(f"NaN/Inf type loss in batch {num_batches}, skipping")
                if torch.isnan(forecast_loss) or torch.isinf(forecast_loss):
                    self.logger.warning(f"NaN/Inf forecast loss in batch {num_batches}, skipping")
                if torch.isnan(variance_loss) or torch.isinf(variance_loss):
                    self.logger.warning(f"NaN/Inf variance loss in batch {num_batches}")
                num_batches += 1
                continue
            
            combined_loss.backward()

            with torch.no_grad():
                grad_norms = [(name, param.grad.norm().item()) for name, param in self.model.named_parameters() if param.grad is not None]
                grad_norms.sort(key=lambda x: x[1], reverse=True)
                top_3_grads = [(name, round(norm, 4)) for name, norm in grad_norms[:3]]
                calc_grad_norm = torch.sqrt(torch.sum(torch.tensor([g[1]**2 for g in grad_norms])))

            orig_grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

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
        self.logger.info("\n" + "="*80)
        self.logger.info("PHASE 1: MULTI-DOMAIN PRE-TRAINING")
        self.logger.info("="*80)
        
        wd = self.config.get('weight_decay', 0.0)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=wd)
        self.time_loss_weight = float(self.config.get('pretrain_time_loss_weight', 1.0))
        # During pre-training, use a small forecast loss weight (default 0.0 = disabled).
        # Including even a small forecast signal during pre-training prevents the sudden
        # introduction of an unfamiliar loss term when fine-tuning begins.
        self.forecast_loss_weight = float(self.config.get('pretrain_forecast_loss_weight', 0.0))
        self.type_loss_weight = float(self.config.get('pretrain_type_loss_weight', 1.0))
        self.variance_loss_weight = float(self.config.get('variance_loss_weight', 0.0))
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=num_epochs, eta_min=min_lr)
        
        best_loss = float('inf')
        best_dev_loss = float('inf')
        patience_counter = 0
        all_domains = list(self.loader.domains.keys())
        
        for epoch in range(num_epochs):
            epoch_start = time.time()

            # Anneal scheduled sampling: linear ramp from 0 to max over second half of training
            if num_epochs > 1:
                progress = epoch / (num_epochs - 1)
                self.scheduled_sampling_prob = self.scheduled_sampling_max * max(0.0, 2.0 * progress - 1.0)

            # Anneal matching regularizer beta toward 0 (paper Eq. 14)
            if self.matching_loss_anneal and num_epochs > 1:
                self.matching_beta = self.matching_beta_init * (1.0 - progress)

            time_loss, type_loss, forecast_loss, variance_loss, total_loss = self.pretrain_epoch(batch_size, self.config.get('mask_prob', 0.15))

            if self.config.get('pretrain_domain_balanced', True):
                per_domain = [self.evaluate([d], self._val_split, batch_size) for d in all_domains]
                dev_time_loss = np.mean([m['surf_loss'] for m in per_domain])
                dev_type_loss = np.mean([m['type_loss'] for m in per_domain])
                dev_time_rmse_sq = np.mean([m['time_rmse']**2 for m in per_domain])
                dev_variance_loss = np.mean([m['variance_loss'] for m in per_domain])
                dev_total_loss = np.mean([m['loss'] for m in per_domain])
            else:
                dev_metrics = self.evaluate(all_domains, self._val_split, batch_size)
                dev_time_loss = dev_metrics['surf_loss']
                dev_type_loss = dev_metrics['type_loss']
                dev_time_rmse_sq = dev_metrics['time_rmse']**2
                dev_variance_loss = dev_metrics['variance_loss']
                dev_total_loss = dev_metrics['loss']
            
            self.scheduler.step()
            epoch_time = time.time() - epoch_start
            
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
            self.training_history['pretrain']['dev_time_rmse_sq'].append(dev_time_rmse_sq)
            self.training_history['pretrain']['dev_variance_loss'].append(dev_variance_loss)
            self.training_history['pretrain']['dev_total_loss'].append(dev_total_loss)

            self.log_metrics('pretrain', 'all_domains', epoch, -1, {
                'train_loss': total_loss, 'time_loss': time_loss, 'type_loss': type_loss,
                'forecast_loss': forecast_loss, 'variance_loss': variance_loss,
                'dev_loss': dev_total_loss, 'dev_time_loss': dev_time_loss,
                'dev_type_loss': dev_type_loss, 'dev_time_rmse_sq': dev_time_rmse_sq,
                'dev_variance_loss': dev_variance_loss,
                'learning_rate': self.optimizer.param_groups[0]['lr']
            })

            if dev_total_loss < best_dev_loss:
                best_dev_loss = dev_total_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), os.path.join(self.results_dir, model_save_name))
                self.logger.info(
                    f"  → Epoch {epoch}: New best ({self._val_metrics_label.lower()} loss: {best_dev_loss:.6f})"
                )
            else:
                if epoch >= early_stopping_min_epochs:
                    patience_counter += 1

            self.logger.info(
                f"Train Metrics - Epoch {epoch:3d}/{num_epochs} | "
                f"Time: {time_loss:.6f} | Type: {type_loss:.6f} | Forecast: {forecast_loss:.6f} | Variance: {variance_loss:.6f} | "
                f"Total: {total_loss:.6f} | Time: {epoch_time:.2f}s | LR: {self.optimizer.param_groups[0]['lr']:.2e}"
            )
            self.logger.info(
                f" {self._val_metrics_label} - Epoch {epoch:3d}/{num_epochs} | "
                f"Time: {dev_time_loss:.6f} | Type: {dev_type_loss:.6f} | TimeRMSE²: {dev_time_rmse_sq:.6f} | Variance: {dev_variance_loss:.6f} | "
                f"Total: {dev_total_loss:.6f}"
            )

            if patience_counter >= patience and epoch >= early_stopping_min_epochs and perform_early_stopping:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        if best_dev_loss == float('inf') or (best_dev_loss != best_dev_loss):
            self.logger.info(f"Saving final model (no valid {self._val_metrics_label.lower()} loss improvement).")
            torch.save(self.model.state_dict(), os.path.join(self.results_dir, model_save_name))
        
        self.logger.info(f"\nPre-training completed. Best {self._val_metrics_label.lower()} loss: {best_dev_loss:.6f}")
        
        pretrain_hist_out = dict(self.training_history['pretrain'])
        pretrain_hist_out['train_only_validation'] = bool(self.config.get('train_only_validation', False))
        with open(os.path.join(self.results_dir, 'pretrain_history.json'), 'w') as f:
            json.dump(pretrain_hist_out, f, indent=2)
        
        return self.training_history['pretrain']

    # ─────────────────────────────────────────────────────────────
    # Fine-tuning
    # ─────────────────────────────────────────────────────────────

    def finetune_epoch(self, domain_name: str, batch_size: int,
                       valid_type_ids: Optional[List[int]] = None):
        self.model.train()
        
        domain_data = self.loader.get_domain_data(domain_name, 'train')
        indices = np.random.permutation(len(domain_data))
        
        total_combined_loss = 0.0
        total_time_loss = 0.0
        total_type_loss = 0.0
        total_forecast_loss = 0.0
        total_variance_loss = 0.0
        num_batches = 0

        anchor_reg_weight = self.config.get('finetune_anchor_reg_weight', 0.0)
        pretrain_anchor = getattr(self, '_pretrain_anchor', None)

        pbar = tqdm(range(0, len(domain_data), batch_size), desc="Finetuning Batches") 
        for i in pbar:
            batch_indices = indices[i:i+batch_size]
            batch_data = self.loader.get_batch(domain_data, batch_indices, self.device)
            if batch_data is None:
                continue
            
            event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, eos_mask_positions = batch_data

            seq_len = event_times.shape[1]
            causal_mask = torch.triu(torch.ones((seq_len, seq_len), device=self.device), diagonal=1).bool()
            
            self.optimizer.zero_grad(set_to_none=True)
            
            result = self._forward_and_loss(
                event_times, inter_event_times, event_types, lengths, T_obs,
                causal_mask, eos_mask_positions, eos_mask_positions,
                valid_type_ids=valid_type_ids)

            combined_loss = result['combined_loss']
            time_loss = result['time_loss']
            type_loss = result['type_loss']
            forecast_loss = result['forecast_loss']
            variance_loss = result['variance_loss']

            if torch.isnan(combined_loss) or torch.isinf(combined_loss):
                self.logger.warning(f"NaN/Inf loss in fine-tuning batch {num_batches}, skipping")
                continue

            # Proximal anchor regularization: L2 penalty on parameter drift from pre-trained weights.
            # This prevents catastrophic forgetting during fine-tuning.
            if anchor_reg_weight > 0.0 and pretrain_anchor is not None:
                anchor_loss = sum(
                    (p - pretrain_anchor[n]).pow(2).sum()
                    for n, p in self.model.named_parameters()
                    if n in pretrain_anchor
                )
                combined_loss = combined_loss + anchor_reg_weight * anchor_loss

            combined_loss.backward()

            with torch.no_grad():
                grad_norms = [(name, param.grad.norm().item()) for name, param in self.model.named_parameters() if param.grad is not None]
                grad_norms.sort(key=lambda x: x[1], reverse=True)
                top_3_grads = [(name, round(norm, 4)) for name, norm in grad_norms[:3]]
                calc_grad_norm = torch.sqrt(torch.sum(torch.tensor([g[1]**2 for g in grad_norms])))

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
            
            if num_batches % 20 == 0:
                self.log_metrics('finetune', domain_name, -1, num_batches, {
                    'train_loss': combined_loss.item(), 'time_loss': time_loss.item(),
                    'type_loss': type_loss.item(), 'forecast_loss': forecast_loss.item(),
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
                          learning_rate: float, patience: int = 10,
                           early_stopping_min_epochs: int = 10, perform_early_stopping: bool = False,
                           warmup_start_factor: float = 0.1, warmup_end_factor: float = 1.0, 
                           warmup_total_iters: int = 5, min_lr: float = 1e-6):
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"PHASE 2: FINE-TUNING ON {domain_name.upper()}")
        self.logger.info(f"{'='*80}")
        
        pretrain_path = os.path.join(self.results_dir, 'pretrained_foundation.pth')
        if os.path.exists(pretrain_path):
            self.model.load_state_dict(torch.load(pretrain_path, map_location=self.device))
            self.logger.info("✓ Loaded pre-trained foundation model")
        
        self.model.unfreeze_all()
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"✓ Training all parameters: {trainable:,}")

        # Compute domain-specific valid type indices for loss masking (fixes gradient noise
        # from irrelevant classes when fine-tuning on a domain with fewer types than total).
        valid_type_ids = None
        if domain_name in self.loader.starting_type_index_per_domain:
            start_idx = self.loader.starting_type_index_per_domain[domain_name]
            n_domain = self.loader.num_event_types_per_domain[domain_name]
            valid_type_ids = list(range(start_idx, start_idx + n_domain))
            self.logger.info(
                f"✓ Domain type masking: {n_domain} valid types "
                f"(indices {start_idx}–{start_idx + n_domain - 1})"
            )

        # Save a snapshot of pre-trained weights to use as a proximal anchor during
        # fine-tuning, preventing catastrophic forgetting of the foundation representations.
        anchor_reg_weight = self.config.get('finetune_anchor_reg_weight', 0.0)
        if anchor_reg_weight > 0.0:
            self._pretrain_anchor = {
                n: p.detach().clone()
                for n, p in self.model.named_parameters() if p.requires_grad
            }
            self.logger.info(
                f"✓ Pre-trained anchor saved (λ={anchor_reg_weight}) for proximal regularization"
            )
        else:
            self._pretrain_anchor = None
        
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        wd = self.config.get('weight_decay', 0.0)
        self.optimizer = optim.AdamW(trainable_params, lr=learning_rate, weight_decay=wd)
        # For finetuning, restore loss weights from config (per-domain override if set)
        # Note: Hydra DictConfig is dict-like but not isinstance(..., dict); use OmegaConf.is_dict
        def _per_domain_weight(per_domain_key: str) -> float:
            per = self.config.get(per_domain_key)
            is_dict_like = isinstance(per, dict) or (OmegaConf is not None and OmegaConf.is_dict(per))
            if not is_dict_like:
                raise ValueError(
                    f"Expected '{per_domain_key}' to be a dict-like mapping of domain->weight"
                )
            if domain_name not in per:
                raise KeyError(
                    f"Domain '{domain_name}' missing in '{per_domain_key}'"
                )
            return float(per[domain_name])

        self.time_loss_weight = float(self.config.get('finetune_time_loss_weight', 1.0))
        self.forecast_loss_weight = _per_domain_weight('finetune_forecast_loss_weight_per_domain')
        self.type_loss_weight = _per_domain_weight('finetune_type_loss_weight_per_domain')
        self.variance_loss_weight = float(self.config.get('variance_loss_weight', 0.0))
        self.logger.info(
            f"Finetune weights for {domain_name}: time={self.time_loss_weight}, "
            f"type={self.type_loss_weight}, forecast={self.forecast_loss_weight}, variance={self.variance_loss_weight}"
        )


        warmup_scheduler = LambdaLR(self.optimizer, 
                                    lr_lambda=lambda epoch: (warmup_end_factor - warmup_start_factor) / warmup_total_iters * epoch + warmup_start_factor)
        main_scheduler = CosineAnnealingLR(self.optimizer, T_max=num_epochs, eta_min=min_lr)
        self.scheduler = SequentialLR(self.optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[5])
        

        # Fine-tuning uses its own scheduled-sampling ceiling (default 0.0 = disabled).
        # Using poor type predictions as training inputs when accuracy is already low
        # creates a destructive feedback loop, so we keep it off by default.
        finetune_ss_max = self.config.get('finetune_scheduled_sampling_max', 0.0)

        self.training_history['finetune'][domain_name] = {
            'epochs': [], 'train_loss': [], 'time_loss': [], 'type_loss': [],
            'forecast_loss': [], 'variance_loss': [],
            'dev_loss': [], 'dev_accuracy': [], 'dev_time_rmse': [],
            'learning_rate': [], 'time_per_epoch': []
        }
        
        best_dev_loss = float('inf')
        best_dev_time_rmse = float('inf')
        best_dev_type_acc = -1.0
        patience_counter = 0
        
        for epoch in range(num_epochs):
            epoch_start = time.time()

            if num_epochs > 1:
                progress = epoch / (num_epochs - 1)
                self.scheduled_sampling_prob = finetune_ss_max * max(0.0, 2.0 * progress - 1.0)

            # Anneal matching regularizer beta toward 0 during finetune too
            if self.matching_loss_anneal and num_epochs > 1:
                self.matching_beta = self.matching_beta_init * (1.0 - progress)

            train_loss, time_loss, type_loss, forecast_loss, variance_loss = self.finetune_epoch(
                domain_name, batch_size, valid_type_ids=valid_type_ids)
            self.scheduler.step()

            dev_metrics = self.evaluate([domain_name], self._val_split, batch_size, domain_for_acc=domain_name)
            epoch_time = time.time() - epoch_start
            
            hist = self.training_history['finetune'][domain_name]
            hist['epochs'].append(epoch)
            hist['train_loss'].append(train_loss)
            hist['time_loss'].append(time_loss)
            hist['type_loss'].append(type_loss)
            hist['forecast_loss'].append(forecast_loss)
            hist['variance_loss'].append(variance_loss)
            hist['dev_loss'].append(dev_metrics['loss'])
            hist['dev_accuracy'].append(dev_metrics['type_accuracy'])
            hist['dev_time_rmse'].append(dev_metrics['time_rmse'])
            hist['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            hist['time_per_epoch'].append(epoch_time)
            
            self.log_metrics('finetune', domain_name, epoch, -1, {
                'train_loss': train_loss, 'dev_loss': dev_metrics['loss'],
                'dev_accuracy': dev_metrics['type_accuracy'],
                'time_rmse': dev_metrics['time_rmse'],
                'learning_rate': self.optimizer.param_groups[0]['lr']
            })
            
            is_best = dev_metrics['loss'] < best_dev_loss
            if is_best:
                best_dev_loss = dev_metrics['loss']
                patience_counter = 0
                torch.save(self.model.state_dict(), os.path.join(self.results_dir, f'finetuned_{domain_name}.pth'))
                self.logger.info(
                    f"  → Epoch {epoch}: New best ({self._val_metrics_label.lower()} loss: {best_dev_loss:.6f})"
                )
            else:
                patience_counter += 1

            # Save best RMSE and best type-accuracy models when enabled
            if self.config.get('finetune_save_both_best_models', True):
                if dev_metrics['time_rmse'] < best_dev_time_rmse:
                    best_dev_time_rmse = dev_metrics['time_rmse']
                    torch.save(self.model.state_dict(), os.path.join(self.results_dir, f'finetuned_{domain_name}_best_rmse.pth'))
                    self.logger.info(
                        f"  → Epoch {epoch}: New best RMSE ({self._val_metrics_label.lower()}_time_rmse: {best_dev_time_rmse:.6f})"
                    )
                if dev_metrics['type_accuracy'] > best_dev_type_acc:
                    best_dev_type_acc = dev_metrics['type_accuracy']
                    torch.save(self.model.state_dict(), os.path.join(self.results_dir, f'finetuned_{domain_name}_best_acc.pth'))
                    self.logger.info(
                        f"  → Epoch {epoch}: New best type accuracy ({self._val_metrics_label.lower()}_type_acc: {best_dev_type_acc:.4f})"
                    )
            
            if epoch % 5 == 0 or epoch == num_epochs - 1:
                self.logger.info(
                    f"Epoch {epoch:3d}/{num_epochs} | Train: {train_loss:.6f} | "
                    f"{self._val_metrics_label}: {dev_metrics['loss']:.6f} | Acc: {dev_metrics['type_accuracy']:.4f} | "
                    f"RMSE: {dev_metrics['time_rmse']:.4f} | Time: {epoch_time:.2f}s"
                )
            
            if patience_counter >= patience and epoch >= early_stopping_min_epochs and perform_early_stopping:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
        
        self.logger.info(
            f"\nFine-tuning completed. Best {self._val_metrics_label.lower()} loss: {best_dev_loss:.6f} | "
            f"best {self._val_metrics_label.lower()} type acc: {best_dev_type_acc:.4f} | "
            f"best {self._val_metrics_label.lower()} time RMSE: {best_dev_time_rmse:.6f}"
        )
        best_path = os.path.join(self.results_dir, f'finetuned_{domain_name}.pth')
        acc_path = os.path.join(self.results_dir, f'finetuned_{domain_name}_best_acc.pth')
        rmse_path = os.path.join(self.results_dir, f'finetuned_{domain_name}_best_rmse.pth')

        primary = str(self.config.get('finetune_primary_checkpoint', 'loss')).lower().strip()
        if primary not in ('loss', 'type_acc', 'rmse'):
            self.logger.warning(
                f"Unknown finetune_primary_checkpoint={primary!r}; using 'loss'"
            )
            primary = 'loss'

        src_map = {'loss': best_path, 'type_acc': acc_path, 'rmse': rmse_path}
        src = src_map[primary]
        if primary != 'loss' and not os.path.isfile(src):
            self.logger.warning(
                f"finetune_primary_checkpoint={primary} but missing {src}; falling back to loss checkpoint"
            )
            src = best_path

        if os.path.isfile(src):
            try:
                state = torch.load(src, map_location=self.device)
                self.model.load_state_dict(state, strict=True)
            except Exception as e:
                self.logger.warning(f"Failed to load primary checkpoint {src}: {e}")
            else:
                if src != best_path:
                    torch.save(state, best_path)
                    self.logger.info(
                        f"Primary checkpoint '{primary}': wrote aggregated weights to {best_path}"
                    )
                else:
                    self.logger.info(f"Loaded primary finetune checkpoint ({primary}): {src}")
        else:
            self.logger.warning(
                f"No finetuned checkpoint at {best_path}; model weights are last epoch state"
            )

        return self.training_history['finetune'][domain_name]

    # ─────────────────────────────────────────────────────────────
    # Evaluation
    # ─────────────────────────────────────────────────────────────

    def evaluate(self, domains: List[str], split: str = 'test', batch_size: int = 32,
                 domain_for_acc: Optional[str] = None):
        """When domain_for_acc is provided and len(domains)==1, type accuracy is computed only
        over that domain's event type classes (for finetune evaluation).

        ``type_accuracy`` / ``type_accuracy_teacher_tau``: next-type accuracy with the type head
        conditioned on **ground-truth** next inter-arrival τ (teacher forcing). For EasyTPP /
        ADiff-style **predicted-τ** type accuracy, use ``evaluate_one_step_benchmark`` in
        ``forecast.py`` (also wired from ``main.run_enhanced_experiment`` when enabled).
        """
        self.model.eval()

        all_data = []
        for domain_name in domains:
            domain_data = self.loader.get_domain_data(domain_name, split)
            all_data.extend(domain_data)

        valid_type_ids = None
        if domain_for_acc is not None and len(domains) == 1 and domain_for_acc in self.loader.starting_type_index_per_domain:
            start_idx = self.loader.starting_type_index_per_domain[domain_for_acc]
            n_domain = self.loader.num_event_types_per_domain[domain_for_acc]
            valid_type_ids = list(range(start_idx, start_idx + n_domain))
        
        # Accumulators (weighted sums)
        time_losses = []
        type_losses = []
        type_accuracies = []
        forecast_losses = []
        variances_losses = []
        mae_losses = []
        num_time_losses = []
        num_type_losses = []
        num_type_accuracies = []
        num_forecast_losses = []
        num_variance_losses = []
        num_batches = 0

        with torch.no_grad():
            pbar = tqdm(range(0, len(all_data), batch_size), desc="Eval Batches") 
            for i in pbar:
                batch_indices = list(range(i, min(i + batch_size, len(all_data))))
                batch_data = self.loader.get_batch(all_data, batch_indices, self.device)
                if batch_data is None:
                    continue
                
                event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, eos_mask_positions = batch_data

                seq_len = event_times.shape[1]
                causal_mask = torch.triu(torch.ones((seq_len, seq_len), device=self.device), diagonal=1).bool()

                result = self._forward_and_loss(
                    event_times, inter_event_times, event_types, lengths, T_obs,
                    causal_mask, eos_mask_positions, eos_mask_positions,
                    return_num_points=True, return_mae=True, valid_type_ids=valid_type_ids)

                time_loss = result['time_loss']
                type_loss = result['type_loss']
                forecast_loss = result['forecast_loss']
                variance_loss = result['variance_loss']
                mae_loss = result['mae_loss']
                type_accuracy = result['type_accuracy']
                n_time = result.get('num_time', 1)
                n_type = result.get('num_type', 1)
                n_fc = result.get('num_forecast', 1)
                n_var = result.get('num_variance', 1)

                time_losses.append(time_loss.item() * n_time)
                type_losses.append(type_loss.item() * n_type)
                type_accuracies.append(type_accuracy.item() * n_type)
                forecast_losses.append((forecast_loss.item()**2) * n_fc)  # stored as RMSE, square back to MSE for averaging
                variances_losses.append(variance_loss.item() * n_var)
                mae_losses.append(mae_loss.item() * n_fc)

                num_time_losses.append(n_time)
                num_type_losses.append(n_type)
                num_type_accuracies.append(n_type)
                num_forecast_losses.append(n_fc)
                num_variance_losses.append(n_var)
                num_batches += 1
                
                total_loss_display = result['combined_loss']
                tqdm.set_postfix(pbar, {
                    'dev_total_loss': total_loss_display.item(),
                    'dev_time_loss': time_loss.item(),
                    'dev_type_loss': type_loss.item(),
                    'dev_time_rmse': forecast_loss.item(),
                    'dev_variance_loss': variance_loss.item(),
                    'dev_mae_loss': mae_loss.item(),
                })
        
        avg_time_loss = np.sum(time_losses) / max(np.sum(num_time_losses), 1)
        avg_type_loss = np.sum(type_losses) / max(np.sum(num_type_losses), 1)
        avg_type_accuracy = np.sum(type_accuracies) / max(np.sum(num_type_accuracies), 1)
        avg_rmse = np.sqrt(np.sum(forecast_losses) / max(np.sum(num_forecast_losses), 1))
        avg_mae_loss = np.sum(mae_losses) / max(np.sum(num_forecast_losses), 1)
        avg_variance_loss = np.sum(variances_losses) / max(np.sum(num_variance_losses), 1)
        if not np.isfinite(avg_variance_loss):
            avg_variance_loss = 0.0
        
        forecast_w = float(
            getattr(self, 'forecast_loss_weight', self.config.get('pretrain_forecast_loss_weight', 0.0))
        )
        type_w = float(
            getattr(self, 'type_loss_weight', self.config.get('pretrain_type_loss_weight', 1.0))
        )
        variance_w = float(
            getattr(self, 'variance_loss_weight', self.config.get('variance_loss_weight', 0.0))
        )

        # Match _forward_and_loss: forecast term uses sqrt(MSE) per batch (RMSE), not MSE.
        time_w = float(
            getattr(self, 'time_loss_weight', self.config.get('pretrain_time_loss_weight', 1.0))
        )
        avg_loss = (time_w * avg_time_loss
                + forecast_w * avg_rmse
                    + type_w * avg_type_loss
                    + variance_w * avg_variance_loss)
        
        return {
            'loss': avg_loss,
            'surf_loss': avg_time_loss,
            'type_loss': avg_type_loss,
            'variance_loss': avg_variance_loss,
            'time_rmse': avg_rmse,
            'time_mae': avg_mae_loss,
            'type_accuracy': avg_type_accuracy,
            'type_accuracy_teacher_tau': avg_type_accuracy,
            'num_predictions': len(all_data)
        }

    # ─────────────────────────────────────────────────────────────
    # Logging / utility
    # ─────────────────────────────────────────────────────────────

    def log_metrics(self, phase: str, domain: str, epoch: int, batch: int, metrics: dict):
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
                   f"{metrics.get('learning_rate', 'N/A')}\n")

    def record_one_training_batch_memory(self, batch_size: int = 32):
        self.model.train()
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=self.config['pretrain_lr'],
            weight_decay=self.config.get('weight_decay', 1e-4))
        
        combined_data = self.loader.get_combined_data('train')
        indices = np.random.permutation(len(combined_data))

        batch_indices = indices[0:batch_size]
        batch_data = self.loader.create_masked_batch(combined_data, batch_indices, self.device, 0.0)
        if batch_data is None:
            return

        event_times, inter_event_times, event_types, lengths, T_obs, domain_ids, mask_positions, eos_mask_positions = batch_data

        seq_len = event_times.shape[1]
        causal_mask = torch.triu(torch.ones((seq_len, seq_len), device=self.device), diagonal=1).bool()

        if mask_positions is None and eos_mask_positions is None:
            src_key_padding_mask = None
        elif mask_positions is not None and eos_mask_positions is None:
            src_key_padding_mask = mask_positions
        elif mask_positions is None and eos_mask_positions is not None:
            src_key_padding_mask = eos_mask_positions
        else:
            src_key_padding_mask = torch.logical_or(mask_positions, eos_mask_positions)

        self.optimizer.zero_grad(set_to_none=True)

        result = self._forward_and_loss(
            event_times, inter_event_times, event_types, lengths, T_obs,
            causal_mask, src_key_padding_mask, eos_mask_positions)

        combined_loss = result['combined_loss']
        if torch.isnan(combined_loss) or torch.isinf(combined_loss):
            print("Losses:", result['time_loss'].item(), result['type_loss'].item(), result['forecast_loss'].item())
            return
        
        combined_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return torch.cuda.max_memory_allocated(self.device)