"""
RobustHAR-SSM v2: Stage 2 — Supervised Fine-tuning
====================================================
Loads pretrained encoder weights (from Stage 1), discards decoder,
attaches classification head, and fine-tunes for activity recognition.

Usage:
    python finetune.py                              # Full fine-tuning with pretrained weights
    python finetune.py --no_pretrain                # Train from scratch (for ablation)
    python finetune.py --epochs 2 --smoke_test      # Quick validation
    python finetune.py --use_spectral_fusion False  # Ablation: disable spectral fusion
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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score

from dataset import get_dataloaders
from model import RobustHARSSM
from augmentation import SensorAugmentation
from train_utils import (
    set_seed, count_parameters, WarmupCosineScheduler,
    timeseries_mixup, mixup_criterion,
    create_output_dirs, save_training_plots
)


def finetune_epoch(model, dataloader, optimizer, device, criterion,
                   augmenter=None, use_mixup=True, mixup_alpha=0.2):
    """One epoch of supervised fine-tuning with optional mixup."""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        # Data augmentation
        if augmenter is not None:
            x = augmenter(x)

        optimizer.zero_grad()

        # Mixup
        if use_mixup:
            x_mixed, y_a, y_b, lam = timeseries_mixup(x, y, alpha=mixup_alpha)
            logits = model(x_mixed, mode='classify')
            loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
        else:
            logits = model(x, mode='classify')
            loss = criterion(logits, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

        # Track predictions (on unmixed data for accurate metrics)
        with torch.no_grad():
            clean_logits = model(x, mode='classify')
            preds = torch.argmax(clean_logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    num_batches = len(dataloader)
    train_acc = accuracy_score(all_targets, all_preds)
    return total_loss / num_batches, train_acc


def validate_epoch(model, dataloader, device):
    """Validate model and compute all metrics."""
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x, mode='classify')
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    acc = accuracy_score(all_targets, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_targets, all_preds, average='macro', zero_division=0
    )

    # Compute val loss
    val_loss = 0.0
    criterion = nn.CrossEntropyLoss(reduction='sum')
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x, mode='classify')
            val_loss += criterion(logits, y).item()
    val_loss /= len(dataloader.dataset)

    return val_loss, acc, precision, recall, f1


def load_pretrained_weights(model, checkpoint_path, device):
    """Load pretrained encoder weights, skip decoder weights."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint['model_state_dict']

    # Filter out decoder weights — we discard the pretrain decoder
    encoder_state = {k: v for k, v in state_dict.items()
                     if not k.startswith('decoder.')}

    # Load with strict=False to allow missing classification head weights
    missing, unexpected = model.load_state_dict(encoder_state, strict=False)
    print(f"  Loaded pretrained weights from: {checkpoint_path}")
    print(f"  Missing keys (expected — cls_head & decoder): {len(missing)}")
    if unexpected:
        print(f"  Unexpected keys: {unexpected}")
    return model


def run_finetuning(args):
    """Full fine-tuning pipeline."""
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    base_dir = create_output_dirs('results')

    # Data
    root_dir = r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset'
    train_loader, test_loader = get_dataloaders(root_dir=root_dir, batch_size=args.batch_size)

    # Augmenter
    augmenter = SensorAugmentation(
        jitter_sigma=0.05,
        scaling_range=(0.8, 1.2),
        max_shift=10,
        warp_sigma=0.2,
        warp_knots=4,
        p=0.5
    )

    # Model
    model = RobustHARSSM(
        embedding_dim=args.embedding_dim,
        num_ssm_layers=args.num_layers,
        use_spectral_fusion=args.use_spectral_fusion,
        use_cross_product=args.use_cross_product,
    ).to(device)

    param_count = count_parameters(model)
    print(f"Model parameters: {param_count:,} ({param_count/1e6:.2f}M)")

    # Load pretrained weights (if available)
    pretrained_path = os.path.join(base_dir, 'checkpoints', 'pretrained_encoder.pth')
    if not args.no_pretrain and os.path.exists(pretrained_path):
        model = load_pretrained_weights(model, pretrained_path, device)
    elif not args.no_pretrain:
        print(f"  WARNING: Pretrained checkpoint not found at {pretrained_path}")
        print(f"  Training from scratch. Run pretrain.py first for best results.")

    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=5, total_epochs=args.epochs)

    # Loss
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Tracking
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'val_f1': [], 'val_prec': [], 'val_rec': []
    }
    best_f1 = 0.0
    patience_counter = 0
    variant_name = args.variant_name
    checkpoint_path = os.path.join(base_dir, 'checkpoints', f'best_{variant_name}.pth')

    print(f"\n{'=' * 60}")
    print(f"  Stage 2: Fine-tuning — {variant_name}")
    print(f"  Pretrained: {not args.no_pretrain}")
    print(f"  Spectral: {args.use_spectral_fusion} | Cross-Product: {args.use_cross_product}")
    print(f"  Epochs: {args.epochs} | LR: {args.lr} | Mixup: {args.use_mixup}")
    print(f"{'=' * 60}")

    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = finetune_epoch(
            model, train_loader, optimizer, device, criterion,
            augmenter=augmenter, use_mixup=args.use_mixup, mixup_alpha=0.2
        )
        val_loss, val_acc, val_prec, val_rec, val_f1 = validate_epoch(
            model, test_loader, device
        )
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['val_prec'].append(val_prec)
        history['val_rec'].append(val_rec)

        lr = scheduler.get_last_lr()[0]
        print(f"  Epoch [{epoch:3d}/{args.epochs}] "
              f"Loss: {train_loss:.4f} | Val: {val_loss:.4f} | "
              f"Acc: {val_acc:.4f} | F1: {val_f1:.4f} | LR: {lr:.6f}")

        # Checkpointing + early stopping
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)
            print(f"    -> Saved best (F1: {best_f1:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    elapsed = time.time() - start_time
    print(f"\n  Fine-tuning complete in {elapsed/60:.1f} minutes")
    print(f"  Best F1: {best_f1:.4f}")

    # Save plots & metrics
    save_training_plots(history, os.path.join(base_dir, 'plots'), variant_name)
    metrics_df = pd.DataFrame(history)
    metrics_df.index = range(1, len(metrics_df) + 1)
    metrics_df.index.name = 'epoch'
    metrics_df.to_csv(os.path.join(base_dir, 'metrics', f'{variant_name}_metrics.csv'))

    # Reload best model
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    return model, best_f1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage 2: Supervised Fine-tuning')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--embedding_dim', type=int, default=192)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--variant_name', type=str, default='v2_full')
    parser.add_argument('--no_pretrain', action='store_true', help='Skip loading pretrained weights')
    parser.add_argument('--use_spectral_fusion', type=lambda s: s.lower() == 'true', default=True)
    parser.add_argument('--use_cross_product', type=lambda s: s.lower() == 'true', default=True)
    parser.add_argument('--use_mixup', type=lambda s: s.lower() == 'true', default=True)
    parser.add_argument('--smoke_test', action='store_true')
    args = parser.parse_args()

    if args.smoke_test:
        args.epochs = 2
        print("[SMOKE TEST MODE] Running 2 epochs only")

    run_finetuning(args)
