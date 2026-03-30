"""
RobustHAR-SSM v2: Shared Training Utilities
============================================
Contains: WarmupCosineScheduler, timeseries_mixup, set_seed, count_parameters
"""
import os
import random
import numpy as np
import torch
import torch.optim as optim
import matplotlib.pyplot as plt


def set_seed(seed=42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class WarmupCosineScheduler:
    """Linear warmup for warmup_epochs, then cosine annealing for remaining epochs."""
    def __init__(self, optimizer, warmup_epochs, total_epochs):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            else:
                progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
                return 0.5 * (1.0 + np.cos(np.pi * progress))

        self.scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def step(self):
        self.scheduler.step()

    def get_last_lr(self):
        return self.scheduler.get_last_lr()


def timeseries_mixup(x, y, alpha=0.2):
    """
    Time-series mixup augmentation. Interpolates between pairs of samples.
    
    Args:
        x: [B, T, C] input tensor
        y: [B] label tensor (long)
        alpha: mixup interpolation strength (Beta distribution parameter)
    
    Returns:
        x_mixed: [B, T, C] interpolated input
        y_a: [B] labels of first sample
        y_b: [B] labels of second sample
        lam: float, the mixup ratio
    """
    if alpha <= 0:
        return x, y, y, 1.0

    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1.0 - lam)  # Ensure lam >= 0.5 for stability

    B = x.shape[0]
    index = torch.randperm(B, device=x.device)

    x_mixed = lam * x + (1.0 - lam) * x[index]
    y_a = y
    y_b = y[index]

    return x_mixed, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute mixup loss as weighted combination."""
    return lam * criterion(pred, y_a) + (1.0 - lam) * criterion(pred, y_b)


def create_output_dirs(base_dir='results_v2'):
    """Create all required output directories."""
    dirs = [
        f'{base_dir}/checkpoints',
        f'{base_dir}/plots',
        f'{base_dir}/tables',
        f'{base_dir}/metrics',
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    return base_dir


def save_training_plots(history, save_dir, variant_name="model"):
    """Save comprehensive training plots."""
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history['train_loss']) + 1)

    # Loss
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['train_loss'], label='Train Loss', linewidth=1.5)
    if 'val_loss' in history:
        plt.plot(epochs, history['val_loss'], label='Val Loss', linewidth=1.5, linestyle='--')
    plt.title(f'{variant_name} — Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{variant_name}_loss.png'), dpi=150)
    plt.close()

    # Accuracy (if available)
    if 'val_acc' in history:
        plt.figure(figsize=(8, 5))
        if 'train_acc' in history:
            plt.plot(epochs, history['train_acc'], label='Train Acc', linewidth=1.5)
        plt.plot(epochs, history['val_acc'], label='Val Acc', linewidth=1.5, linestyle='--')
        plt.title(f'{variant_name} — Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{variant_name}_accuracy.png'), dpi=150)
        plt.close()

    # F1 (if available)
    if 'val_f1' in history:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history['val_f1'], label='Val Macro F1', linewidth=1.5, color='green')
        plt.title(f'{variant_name} — Macro F1')
        plt.xlabel('Epoch')
        plt.ylabel('F1 Score')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{variant_name}_f1.png'), dpi=150)
        plt.close()
