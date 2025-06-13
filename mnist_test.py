import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import random
import os
from typing import Tuple, List, Optional
import math
from torchdiffeq import odeint

from torchcfm.models.unet import UNetModel

class ConditionalFlowMatcher:
    """Simple Conditional Flow Matching implementation"""
    
    def __init__(self, sigma=0.0):
        self.sigma = sigma
    
    def sample_location_and_conditional_flow(self, x0, x1):
        """Sample location and conditional flow for CFM training"""
        batch_size = x0.shape[0]
        t = torch.rand(batch_size, device=x0.device)
        
        # Expand t to match tensor dimensions
        t_expanded = t.view(batch_size, 1, 1, 1)
        
        # Linear interpolation path
        xt = (1 - t_expanded) * x0 + t_expanded * x1
        
        # Add noise if sigma > 0
        if self.sigma > 0:
            noise = torch.randn_like(xt) * self.sigma
            xt = xt + noise
        
        # Conditional vector field (derivative of the path)
        ut = x1 - x0
        
        return t, xt, ut


class SurFModel(nn.Module):
    """Main SurF model using UNet backbone"""
    
    def __init__(self, dim: Tuple[int, int, int] = (1, 28, 28)):
        super(SurFModel, self).__init__()
        
        self.unet = UNetModel(dim=dim, num_channels=32, num_res_blocks=1)
        self.dim = dim
        
    def get_velocity(self, t: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """Get velocity field values for images"""
        return self.unet(t, images)
    
    def get_intensity(self, t: torch.Tensor, images: torch.Tensor) -> torch.Tensor:
        """Get intensity function values for images"""
        # For simplicity, use same network but with different interpretation
        return F.softplus(self.unet(t, images))


class SurFVectorField(nn.Module):
    """Vector field wrapper for ODE integration"""
    
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, t, x):
        # Ensure t is properly shaped for batch operations
        if t.dim() == 0:
            t = t.expand(x.shape[0])
        return self.model.get_velocity(t, x)


class MNISTEventDataset(Dataset):
    """Dataset for MNIST images as event data"""
    
    def __init__(self, mnist_dataset):
        self.mnist_dataset = mnist_dataset
        
    def __len__(self):
        return len(self.mnist_dataset)
    
    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get MNIST image and create censoring mask
        Returns:
            image: Normalized image tensor
            censoring_mask: Binary mask for censoring
        """
        image, label = self.mnist_dataset[idx]
        
        # Normalize to [0, 1] range
        if image.max() > 1.0:
            image = image / 255.0
        
        # Create random censoring mask
        censoring_threshold = torch.rand_like(image) * 0.5 + 0.5  # [0.5, 1.0]
        censoring_mask = (image <= censoring_threshold).float()
        
        return image, censoring_mask


class SurFTrainer:
    """Trainer class for SurF model with UNet backbone"""

    def __init__(
        self,
        model,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        save_dir: str = './surf_checkpoints',
        sigma: float = 0.0
    ):
        self.model = model.to(device)
        self.device = device
        self.save_dir = save_dir
        self.sigma = sigma
        self.FM = ConditionalFlowMatcher(sigma=sigma)
        
        # Create save directories
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(os.path.join(self.save_dir, 'samples'), exist_ok=True)

        # Optimizer & scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=1e-3, weight_decay=1e-5
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=20, gamma=0.8
        )

    def compute_cfm_loss(self, images: torch.Tensor) -> torch.Tensor:
        """Conditional Flow Matching loss"""
        batch_size = images.shape[0]
        x0 = torch.randn_like(images)  # Gaussian noise
        
        t, xt, ut = self.FM.sample_location_and_conditional_flow(x0, images)
        pred_v = self.model.get_velocity(t, xt)
        
        return F.mse_loss(pred_v, ut)

    def compute_censored_loss(self, images: torch.Tensor, censor_masks: torch.Tensor) -> torch.Tensor:
        """Survival-analysis–style censored loss"""
        # Create dummy time tensor for intensity computation
        t = torch.zeros(images.shape[0], device=images.device)
        
        intensities = self.model.get_intensity(t, images)
        cum_int = intensities.sum(dim=(2, 3))
        events = 1 - censor_masks.sum(dim=(1, 2, 3)) / (censor_masks.shape[1] * censor_masks.shape[2] * censor_masks.shape[3])
        
        # Simplified censored loss
        log_int = torch.log(cum_int + 1e-8)
        return -events.mean() * log_int.mean() + cum_int.mean()

    def train_step(self, images: torch.Tensor, censor_masks: torch.Tensor, alpha: float = 1.0):
        images = images.to(self.device)
        censor_masks = censor_masks.to(self.device)

        self.optimizer.zero_grad()
        loss_cfm = self.compute_cfm_loss(images)
        loss_cens = self.compute_censored_loss(images, censor_masks)
        total = loss_cfm + alpha * loss_cens
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return total.item(), loss_cfm.item(), loss_cens.item()

    def save_model(self, epoch: int, loss: float):
        ckpt = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss
        }
        torch.save(ckpt, os.path.join(self.save_dir, 'latest_checkpoint.pth'))
        torch.save(ckpt, os.path.join(self.save_dir, f'checkpoint_epoch_{epoch}.pth'))
        print(f"[SurFTrainer] Saved checkpoint for epoch {epoch}")

    def generate_and_save_samples(self, epoch: int, num_samples: int = 16):
        """Generate samples using ODE integration"""
        self.model.eval()
        with torch.no_grad():
            # Create sampler and generate samples
            sampler = SurFSampler(self.model, self.device)
            gen = sampler.sample_images(num_samples)
            
            fig, axes = plt.subplots(4, 4, figsize=(8,8))
            fig.suptitle(f'Generated Samples — Epoch {epoch}', fontsize=16)
            for i in range(num_samples):
                r, c = divmod(i, 4)
                axes[r,c].imshow(gen[i,0].cpu(), cmap='gray')
                axes[r,c].axis('off')
            plt.tight_layout()
            path = os.path.join(self.save_dir, 'samples', f'samples_epoch_{epoch:03d}.png')
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"[SurFTrainer] Saved samples to {path}")
        self.model.train()

    def train(
        self,
        dataloader: DataLoader,
        num_epochs: int = 100,
        alpha: float = 1.0,
        log_interval: int = 5,
        save_interval: int = 5
    ):
        """Full training loop"""
        self.model.train()
        for epoch in range(1, num_epochs+1):
            tot_loss = cfm_acc = cens_acc = 0.0
            for imgs, masks in dataloader:
                t, c, s = self.train_step(imgs, masks, alpha)
                tot_loss += t
                cfm_acc  += c
                cens_acc += s

            self.scheduler.step()
            n = len(dataloader)
            if epoch % log_interval == 0:
                print(f"Epoch {epoch}/{num_epochs}  "
                      f"Total={tot_loss/n:.4f}  CFM={cfm_acc/n:.4f}  Cens={cens_acc/n:.4f}  "
                      f"LR={self.scheduler.get_last_lr()[0]:.2e}")

            if epoch % save_interval == 0 or epoch==num_epochs:
                avg = tot_loss/n
                self.save_model(epoch, avg)
                self.generate_and_save_samples(epoch)


class SurFSampler:
    """ODE-based sampling utilities for SurF model with UNet backbone"""

    def __init__(self, model, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
        self.vector_field = SurFVectorField(self.model)

    def sample_images(self, num_samples: int, T=1.0, method='dopri5', rtol=1e-5, atol=1e-6) -> torch.Tensor:
        """Generate samples using ODE integration"""
        with torch.no_grad():
            shape = (num_samples, *self.model.dim)  # e.g., (B, C, H, W)
            z0 = torch.randn(shape, device=self.device)  # start from Gaussian noise
            
            # Time points for integration
            t = torch.tensor([0., T], device=self.device)
            
            # ODE integration
            zt = odeint(
                self.vector_field, 
                z0, 
                t, 
                method=method,
                rtol=rtol,
                atol=atol
            )
            
            # Get final samples and clamp to valid range
            samples = zt[1].clamp(0, 1)  # zt[1] is the final time point
            
        return samples

    def load_checkpoint(self, checkpoint_path: str):
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        print(f"[SurFSampler] Model loaded from {checkpoint_path}")
        return ckpt.get('epoch'), ckpt.get('loss')


def create_comparison_figure(original_loader, sampler, save_path: str, num_examples: int = 8):
    """Create comparison figure between original and generated images"""
    # Get original images
    original_images = []
    for batch_idx, (images, _) in enumerate(original_loader):
        for i in range(min(num_examples, images.shape[0])):
            original_images.append(images[i, 0].numpy())
        if len(original_images) >= num_examples:
            break
    
    # Generate samples
    generated_samples = sampler.sample_images(num_examples)
    
    # Create figure
    fig, axes = plt.subplots(2, num_examples, figsize=(16, 4))
    
    # Plot original images
    for i in range(num_examples):
        axes[0, i].imshow(original_images[i], cmap='gray')
        axes[0, i].set_title('Original')
        axes[0, i].axis('off')
    
    # Plot generated images
    for i in range(num_examples):
        axes[1, i].imshow(generated_samples[i, 0].cpu().numpy(), cmap='gray')
        axes[1, i].set_title('Generated')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# Main execution
def main():
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load MNIST dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    # Load training data
    mnist_train = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    
    mnist_test = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )
    
    # Create event datasets
    train_dataset = MNISTEventDataset(mnist_train)
    test_dataset = MNISTEventDataset(mnist_test)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=64, shuffle=True, num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=64, shuffle=False, num_workers=2
    )
    
    # Initialize model with UNet backbone
    model = SurFModel(dim=(1, 28, 28))
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Initialize trainer
    trainer = SurFTrainer(model, device, save_dir='./surf_unet_checkpoints')
    
    # Train model
    print("Starting training with UNet backbone...")
    trainer.train(
        train_loader, 
        num_epochs=1000,  # Reduced for testing
        alpha=0.1,  # Small weight for censored loss
        log_interval=10, 
        save_interval=10
    )
    
    # Initialize sampler and load latest checkpoint
    sampler = SurFSampler(model, device)
    
    # Create final comparison
    print("Creating final comparison figure...")
    create_comparison_figure(
        test_loader, sampler, 
        './surf_unet_checkpoints/final_comparison.png'
    )
    
    print("Training completed! Check ./surf_unet_checkpoints/ for saved models and samples.")


if __name__ == "__main__":
    main()