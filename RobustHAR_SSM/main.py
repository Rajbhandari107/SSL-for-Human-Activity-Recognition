"""
RobustHAR-SSM: Complete Experiment Pipeline
=============================================
Runs the full two-stage training pipeline and ablation study:
  Stage 1: Masked Autoencoder Pretraining
  Stage 2: Fine-tuning with ablation variants

Ablation Variants:
  A — Base BiSSM (no spectral, no cross-modal, no pretrain)
  B — + Spectral Fusion
  C — + Cross-Product Interaction
  D — Full model + Masked Pretraining

Also evaluates robustness under 5%, 10%, 15% missing sensors.

Usage:
    python run_experiments.py              # Full pipeline
    python run_experiments.py --skip_pretrain  # Skip Stage 1 (if already done)
"""
import os
import sys
import random
import argparse
import time
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
from sklearn.metrics import precision_recall_fscore_support

from dataset import load_dataset
from model import RobustHARSSM
from augmentation import SensorAugmentation
from train_utils import (
    set_seed, count_parameters, WarmupCosineScheduler,
    timeseries_mixup, mixup_criterion,
    create_output_dirs, save_training_plots
)
from pretrain import run_pretraining
from finetune import finetune_epoch, validate_epoch, load_pretrained_weights


# ======================== Config ========================

EMBEDDING_DIM = 192
NUM_SSM_LAYERS = 4
PRETRAIN_EPOCHS = 200
FINETUNE_EPOCHS = 100
PATIENCE = 20
PRETRAIN_LR = 1e-3
FINETUNE_LR = 5e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64


# ======================== Confusion Matrix ========================

def generate_confusion_matrix(model, dataloader, device, save_path, title='RobustHAR-SSM'):
    """Generate and save a confusion matrix heatmap."""
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x, mode='classify')
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    cm = confusion_matrix(all_targets, all_preds)
    labels = ['Walking', 'WalkingUp', 'WalkingDown', 'Sitting', 'Standing', 'Laying']

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title(f'Confusion Matrix — {title}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix: {save_path}")


# ======================== Robustness Evaluation ========================

def simulate_corruption(x, missing_rate, method='random'):
    """Corrupt input tensor x [B, 128, 6] with given missing_rate."""
    if missing_rate == 0.0:
        return x

    x_corrupt = x.clone()
    B, T, C = x.shape
    device = x.device

    if method == 'random':
        mask = torch.rand((B, T, C), device=device) < missing_rate
        x_corrupt[mask] = 0.0
    elif method == 'segment':
        mask_length = int(T * missing_rate)
        for b in range(B):
            start = np.random.randint(0, max(1, T - mask_length))
            x_corrupt[b, start:start + mask_length, :] = 0.0
    elif method == 'channel':
        num_channels_to_drop = max(1, int(C * missing_rate * 3))
        for b in range(B):
            channels = np.random.choice(C, min(num_channels_to_drop, C), replace=False)
            x_corrupt[b, :, channels] = 0.0
    elif method == 'modality':
        for b in range(B):
            if random.random() < missing_rate * 3:
                if random.random() < 0.5:
                    x_corrupt[b, :, 0:3] = 0.0
                else:
                    x_corrupt[b, :, 3:6] = 0.0

    return x_corrupt


def evaluate_robustness(model, dataloader, device, missing_rates=[0.0, 0.05, 0.10, 0.15]):
    """Evaluate model robustness across corruption methods and rates."""
    model.eval()
    methods = ['random', 'segment', 'channel', 'modality']
    results = {}

    for rate in missing_rates:
        rate_f1_scores = []
        for method in methods:
            all_preds, all_targets = [], []
            with torch.no_grad():
                for x, y in dataloader:
                    x, y = x.to(device), y.to(device)
                    x_corrupt = simulate_corruption(x, missing_rate=rate, method=method)
                    logits = model(x_corrupt, mode='classify')
                    preds = torch.argmax(logits, dim=1)
                    all_preds.extend(preds.cpu().numpy())
                    all_targets.extend(y.cpu().numpy())

            f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
            rate_f1_scores.append(f1)

        avg_f1 = np.mean(rate_f1_scores)
        label = "Clean" if rate == 0.0 else f"{int(rate * 100)}% Missing"
        results[label] = round(avg_f1, 4)

    return results


# ======================== Single Variant Training ========================

def train_variant(variant_name, use_spectral, use_cross_product, use_pretrained,
                  train_loader, test_loader, device, base_dir, is_debug=False):
    """Train a single ablation variant and return best metrics + model."""
    print(f"\n{'=' * 60}")
    print(f"  Training: {variant_name}")
    print(f"  Spectral: {use_spectral} | Cross-Product: {use_cross_product} | Pretrained: {use_pretrained} | Debug: {is_debug}")
    print(f"{'=' * 60}")

    model = RobustHARSSM(
        num_classes=5, # Explicitly set to 5 classes as per instruction
        embedding_dim=EMBEDDING_DIM,
        num_ssm_layers=NUM_SSM_LAYERS,
        use_spectral_fusion=use_spectral,
        use_cross_product=use_cross_product,
    ).to(device)

    param_count = count_parameters(model)
    print(f"  Parameters: {param_count:,} ({param_count/1e6:.2f}M)")

    # Load pretrained weights if available and requested
    pretrained_path = os.path.join(base_dir, 'checkpoints', 'pretrained_encoder.pth')
    if use_pretrained and os.path.exists(pretrained_path):
        model = load_pretrained_weights(model, pretrained_path, device)

    # Augmenter
    augmenter = SensorAugmentation(
        jitter_sigma=0.05, scaling_range=(0.8, 1.2),
        max_shift=10, warp_sigma=0.2, warp_knots=4, p=0.5
    )

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=FINETUNE_LR, weight_decay=WEIGHT_DECAY)
    
    epochs = 5 if is_debug else FINETUNE_EPOCHS
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=min(5, epochs), total_epochs=epochs)
    import torch.nn as nn
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Train
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'val_f1': [], 'val_prec': [], 'val_rec': []
    }
    best_f1 = 0.0
    patience_counter = 0
    checkpoint_name = 'debug_model.pth' if is_debug else f'best_{variant_name}.pth'
    checkpoint_path = os.path.join(base_dir, 'checkpoints', checkpoint_name)

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = finetune_epoch(
            model, train_loader, optimizer, device, criterion,
            augmenter=augmenter, use_mixup=True, mixup_alpha=0.2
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
        print(f"  [{epoch:3d}/{FINETUNE_EPOCHS}] Loss: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | Acc: {val_acc:.4f} | F1: {val_f1:.4f} | LR: {lr:.6f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), checkpoint_path)
            print(f"    -> Saved best (F1: {best_f1:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Save plots & metrics
    save_training_plots(history, os.path.join(base_dir, 'plots'), variant_name)
    metrics_df = pd.DataFrame(history)
    metrics_df.index = range(1, len(metrics_df) + 1)
    metrics_df.index.name = 'epoch'
    metrics_df.to_csv(os.path.join(base_dir, 'metrics', f'{variant_name}_metrics.csv'))

    # Load best model
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # Final eval
    _, final_acc, final_prec, final_rec, final_f1 = validate_epoch(model, test_loader, device)
    return model, final_acc, final_prec, final_rec, final_f1


# ======================== Main ========================

def main(args):
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_dir = create_output_dirs('results')

    print(f"\n{'=' * 60}")
    print(f"  RobustHAR-SSM — Complete Experiment Pipeline")
    print(f"  Device: {device}")
    print(f"  Train dataset: {args.train_dataset.upper()}")
    print(f"  Test dataset: {args.test_dataset.upper()}")
    print(f"  Embedding: {EMBEDDING_DIM} | Layers: {NUM_SSM_LAYERS}")
    print(f"{'=' * 60}")

    # Get dataloaders
    train_loader, _ = load_dataset(name=args.train_dataset, root_dir=args.train_data_dir, batch_size=BATCH_SIZE)
    _, test_loader = load_dataset(name=args.test_dataset, root_dir=args.test_data_dir, batch_size=BATCH_SIZE)
    
    # NORMALIZATION (CRITICAL FIX)
    # Compute stats strictly from train
    train_mean = train_loader.dataset.data.mean(dim=(0, 1), keepdim=True)
    train_std = train_loader.dataset.data.std(dim=(0, 1), keepdim=True) + 1e-8
    
    # Safely apply to both
    train_loader.dataset.data = (train_loader.dataset.data - train_mean) / train_std
    if test_loader is not None:
        test_loader.dataset.data = (test_loader.dataset.data - train_mean) / train_std
        
    if args.debug_mode:
        print("\n=== DEBUG MODE ENABLED ===")
        args.skip_pretrain = True
        train_loader.dataset.data = train_loader.dataset.data[:2000]
        train_loader.dataset.labels = train_loader.dataset.labels[:2000]
        if test_loader is not None:
            test_loader.dataset.data = test_loader.dataset.data[:500]
            test_loader.dataset.labels = test_loader.dataset.labels[:500]
            
    print("=== Training Dataset Scale Verification ===")
    print(f"[{args.train_dataset}] X_train.mean():", train_loader.dataset.data.mean().item(), "X_train.std():", train_loader.dataset.data.std().item())
    print("Train labels unique:", set(train_loader.dataset.labels.numpy()))
    print("Test labels unique:", set(test_loader.dataset.labels.numpy()) if test_loader else "N/A")
    print("===========================================\n")

    # ============================================================
    # Stage 1: Masked Autoencoder Pretraining
    # ============================================================
    if not args.skip_pretrain:
        print(f"\n{'=' * 60}")
        print("  STAGE 1: Masked Autoencoder Pretraining")
        print(f"{'=' * 60}")

        # Create a namespace for pretrain args
        class PretrainArgs:
            epochs = PRETRAIN_EPOCHS
            batch_size = BATCH_SIZE
            lr = PRETRAIN_LR
            weight_decay = WEIGHT_DECAY
            embedding_dim = EMBEDDING_DIM
            num_layers = NUM_SSM_LAYERS
            smoke_test = False

        run_pretraining(PretrainArgs())
    else:
        print("\n  Skipping Stage 1 (--skip_pretrain)")

    # ============================================================
    # Stage 2: Ablation Study (Fine-tuning variants)
    # ============================================================
    print(f"\n{'=' * 60}")
    print("  STAGE 2: Ablation Fine-tuning")
    print(f"{'=' * 60}")

    # Define ablation variants
    variants = {
        'Variant_A_Base': {
            'use_spectral': False, 'use_cross_product': False, 'use_pretrained': False
        },
        'Variant_B_Spectral': {
            'use_spectral': True, 'use_cross_product': False, 'use_pretrained': False
        },
        'Variant_C_CrossProduct': {
            'use_spectral': False, 'use_cross_product': True, 'use_pretrained': False
        },
        'Variant_D_Full': {
            'use_spectral': True, 'use_cross_product': True, 'use_pretrained': True if not args.skip_pretrain else False
        },
    }
    
    if args.debug_mode:
        variants = {
            'Variant_D_Full': {
                'use_spectral': True, 'use_cross_product': True, 'use_pretrained': False
            }
        }

    ablation_results = {}
    trained_models = {}

    for variant_name, config in variants.items():
        model, acc, prec, rec, f1 = train_variant(
            variant_name=variant_name,
            use_spectral=config['use_spectral'],
            use_cross_product=config['use_cross_product'],
            use_pretrained=config['use_pretrained'],
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            base_dir=base_dir,
            is_debug=getattr(args, 'debug_mode', False)
        )
        ablation_results[variant_name] = {
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'Macro F1': round(f1, 4)
        }
        trained_models[variant_name] = model

    # Save ablation table
    ablation_df = pd.DataFrame.from_dict(ablation_results, orient='index')
    ablation_df.index.name = 'Model'
    ablation_df.to_csv(os.path.join(base_dir, 'tables', 'ablation_results.csv'))
    print(f"\n{'=' * 60}")
    print("  Ablation Results:")
    print(f"{'=' * 60}")
    print(ablation_df.to_string())

    # ============================================================
    # Phase 3: Confusion Matrices
    # ============================================================
    print(f"\n{'=' * 60}")
    print("  PHASE 3: Confusion Matrices")
    print(f"{'=' * 60}")

    for variant_name, model in trained_models.items():
        generate_confusion_matrix(
            model, test_loader, device,
            save_path=os.path.join(base_dir, f'confusion_matrix_{variant_name}.png'),
            title=variant_name.replace('_', ' ')
        )

    # ============================================================
    # Phase 4: Robustness Evaluation
    # ============================================================
    print(f"\n{'=' * 60}")
    print("  PHASE 4: Robustness Evaluation")
    print(f"{'=' * 60}")

    robustness_results = {}
    for variant_name, model in trained_models.items():
        print(f"  Evaluating {variant_name} robustness...")
        robustness_results[variant_name] = evaluate_robustness(
            model, test_loader, device
        )

    robust_df = pd.DataFrame.from_dict(robustness_results, orient='index')
    robust_df.index.name = 'Model'
    robust_df.to_csv(os.path.join(base_dir, 'tables', 'robustness_results.csv'))
    print("\n  Robustness Results:")
    print(robust_df.to_string())

    # ============================================================
    # Summary
    # ============================================================
    print(f"\n{'=' * 60}")
    print("  ALL EXPERIMENTS COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Outputs saved to {base_dir}/")
    print(f"    - {base_dir}/checkpoints/")
    print(f"    - {base_dir}/plots/")
    print(f"    - {base_dir}/tables/")
    print(f"    - {base_dir}/metrics/")
    print(f"    - {base_dir}/*.png (confusion matrices)")
    print(f"{'=' * 60}")

    if args.debug_mode:
        print("\n=== DEBUG CROSS-DATASET RESULTS ===")
        # Evaluate on wisdm natively to close debugging logic bounds smoothly
        _, wisdm_loader = load_dataset('wisdm', r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1', batch_size=BATCH_SIZE)
        
        # Apply standard explicit verification extraction math rules correctly matching eval.py configurations 
        wisdm_loader.dataset.data[:, :, :3] = wisdm_loader.dataset.data[:, :, :3] - wisdm_loader.dataset.data[:, :, :3].mean(dim=1, keepdim=True)
        wisdm_loader.dataset.data = (wisdm_loader.dataset.data - train_mean.squeeze()) / train_std.squeeze()
        
        eval_model = RobustHARSSM(embedding_dim=EMBEDDING_DIM, expand=1, use_spectral_fusion=True, use_cross_product=True, num_classes=5).to(device)
        eval_model.load_state_dict(torch.load(os.path.join(base_dir, 'checkpoints', 'debug_model.pth'), map_location=device))
        eval_model.eval()
        
        all_preds, all_targets = [], []
        with torch.no_grad():
            for x, y in wisdm_loader:
                x, y = x.to(device), y.to(device)
                logits = eval_model(x, mode='classify', is_train=False)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y.cpu().numpy())
                
        acc = accuracy_score(all_targets, all_preds) * 100
        f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0) * 100
        print(f"Accuracy = {acc:.1f}%")
        print(f"Macro F1 = {f1:.1f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RobustHAR-SSM Complete Experiment Pipeline')
    parser.add_argument('--debug_mode', action='store_true', help='Enable fast sanity-check zero-shot mode')
    parser.add_argument('--skip_pretrain', action='store_true',
                        help='Skip Stage 1 pretraining (use existing checkpoint)')
    parser.add_argument('--train_dataset', type=str, default='uci', choices=['uci', 'wisdm'])
    parser.add_argument('--test_dataset', type=str, default='wisdm', choices=['uci', 'wisdm'])
    parser.add_argument('--train_data_dir', type=str, default=r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset')
    parser.add_argument('--test_data_dir', type=str, default=r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1')
    args = parser.parse_args()
    
    if args.train_dataset == 'wisdm' and args.train_data_dir == r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset':
        args.train_data_dir = r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1'
        
    if args.test_dataset == 'uci' and args.test_data_dir == r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1':
        args.test_data_dir = r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset'
        
    main(args)
