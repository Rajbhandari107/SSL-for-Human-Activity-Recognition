"""
RobustHAR-SSM v2: Stage 1 — Masked Autoencoder Pretraining
============================================================
Trains the encoder + lightweight decoder to reconstruct masked patches.
No classification head is used — pure self-supervised representation learning.

Usage:
    python pretrain.py                 # Full pretraining (200 epochs)
    python pretrain.py --epochs 2 --smoke_test  # Quick validation
"""
import os
import sys
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloaders
from model import RobustHARSSM
from train_utils import (
    set_seed, count_parameters, WarmupCosineScheduler,
    create_output_dirs, save_training_plots
)
from augmentation import SensorAugmentation


def pretrain_epoch(model, dataloader, optimizer, device, augmenter=None):
    """
    One epoch of masked autoencoder pretraining.
    Loss = MAE on masked patches only.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    criterion = nn.L1Loss(reduction='none')  # MAE per element

    for x, _ in dataloader:  # Labels ignored during pretraining
        x = x.to(device)

        # Optional augmentation
        if augmenter is not None:
            x = augmenter(x)

        optimizer.zero_grad()

        # Forward in pretrain mode
        recon_patches, target_patches, mask_patches = model(x, mode='pretrain')

        # MAE loss on masked positions only
        loss_per_elem = criterion(recon_patches, target_patches)

        if mask_patches is not None and mask_patches.sum() > 0:
            loss = loss_per_elem[mask_patches].mean()
        else:
            # Fallback: if no masking happened, compute on all patches
            loss = loss_per_elem.mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def validate_pretrain(model, dataloader, device):
    """Compute validation reconstruction loss."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    criterion = nn.L1Loss(reduction='none')

    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            recon_patches, target_patches, mask_patches = model(x, mode='pretrain')
            loss_per_elem = criterion(recon_patches, target_patches)

            if mask_patches is not None and mask_patches.sum() > 0:
                loss = loss_per_elem[mask_patches].mean()
            else:
                loss = loss_per_elem.mean()

            total_loss += loss.item()
            num_batches += 1

    return total_loss / max(num_batches, 1)


def run_pretraining(args):
    """Full pretraining pipeline."""
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    base_dir = create_output_dirs('results')

    # Data
    root_dir = r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset'
    train_loader, test_loader = get_dataloaders(root_dir=root_dir, batch_size=args.batch_size)

    # Augmenter (light augmentation during pretraining)
    augmenter = SensorAugmentation(
        jitter_sigma=0.03,
        scaling_range=(0.9, 1.1),
        max_shift=5,
        warp_sigma=0.1,
        warp_knots=4,
        p=0.3
    )

    # Model
    model = RobustHARSSM(
        embedding_dim=args.embedding_dim,
        num_ssm_layers=args.num_layers,
        use_spectral_fusion=True,
        use_cross_product=True,
    ).to(device)

    param_count = count_parameters(model)
    print(f"Model parameters: {param_count:,} ({param_count/1e6:.2f}M)")
    assert param_count < 1_500_000, f"Model exceeds 1.5M parameter budget: {param_count:,}"

    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=10, total_epochs=args.epochs)

    # Training loop
    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')
    checkpoint_path = os.path.join(base_dir, 'checkpoints', 'pretrained_encoder.pth')

    print(f"\n{'=' * 60}")
    print(f"  Stage 1: Masked Autoencoder Pretraining")
    print(f"  Epochs: {args.epochs} | LR: {args.lr} | Dim: {args.embedding_dim}")
    print(f"{'=' * 60}")

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = pretrain_epoch(model, train_loader, optimizer, device, augmenter)
        val_loss = validate_pretrain(model, test_loader, device)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        lr = scheduler.get_last_lr()[0]
        print(f"  Epoch [{epoch:3d}/{args.epochs}] "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | LR: {lr:.6f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_loss': val_loss,
                'config': {
                    'embedding_dim': args.embedding_dim,
                    'num_ssm_layers': args.num_layers,
                    'use_spectral_fusion': True,
                    'use_cross_modal': True,
                }
            }, checkpoint_path)
            print(f"    -> Saved best pretrained model (val_loss: {best_val_loss:.4f})")

    elapsed = time.time() - start_time
    print(f"\n  Pretraining complete in {elapsed/60:.1f} minutes")
    print(f"  Best validation loss: {best_val_loss:.4f}")
    print(f"  Checkpoint saved: {checkpoint_path}")

    # Save plots and metrics
    save_training_plots(history, os.path.join(base_dir, 'plots'), 'pretrain')
    pd.DataFrame(history).to_csv(
        os.path.join(base_dir, 'metrics', 'pretrain_metrics.csv'), index=False
    )

    return checkpoint_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage 1: Masked Autoencoder Pretraining')
    parser.add_argument('--epochs', type=int, default=200, help='Number of pretraining epochs')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--embedding_dim', type=int, default=192, help='Embedding dimension')
    parser.add_argument('--num_layers', type=int, default=4, help='Number of BiSSM layers')
    parser.add_argument('--smoke_test', action='store_true', help='Quick 2-epoch test')
    args = parser.parse_args()

    if args.smoke_test:
        args.epochs = 2
        print("[SMOKE TEST MODE] Running 2 epochs only")

    run_pretraining(args)
