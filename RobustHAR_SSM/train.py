import os
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from augmentation import SensorAugmentation


# Global augmentation instance (used during training only)
_augmenter = SensorAugmentation(
    jitter_sigma=0.05,
    scaling_range=(0.8, 1.2),
    max_shift=10,
    warp_sigma=0.2,
    warp_knots=4,
    p=0.5
)


def train_epoch(model, dataloader, optimizer, scheduler, device, lambda_recon=0.1):
    """
    Trains for one epoch with label smoothing and data augmentation.
    """
    model.train()
    
    total_loss = 0.0
    cls_loss_total = 0.0
    recon_loss_total = 0.0
    
    criterion_cls = nn.CrossEntropyLoss(label_smoothing=0.1)
    criterion_recon = nn.L1Loss(reduction='none')  # MAE per element
    
    all_preds = []
    all_targets = []
    
    for batch_idx, (x, y) in enumerate(dataloader):
        x, y = x.to(device), y.to(device)
        
        # Apply data augmentation (training only)
        x = _augmenter(x)
        
        optimizer.zero_grad()
        
        # Forward pass
        logits, recon_patches, target_patches, mask_patches = model(x, is_train=True)
        
        # 1. Classification Loss (with label smoothing)
        loss_cls = criterion_cls(logits, y)
        
        # 2. Reconstruction Loss (only on masked positions)
        if recon_patches is not None and target_patches is not None:
            loss_l1_full = criterion_recon(recon_patches, target_patches)
            
            if mask_patches is not None and mask_patches.sum() > 0:
                loss_recon = loss_l1_full[mask_patches].mean()
            else:
                loss_recon = torch.tensor(0.0, device=device)
        else:
            loss_recon = torch.tensor(0.0, device=device)
            
        # Total Loss
        loss = loss_cls + lambda_recon * loss_recon
        
        # Backward and step
        loss.backward()
        
        # Gradient Clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        cls_loss_total += loss_cls.item()
        recon_loss_total += loss_recon.item()
        
        # Track predictions for train accuracy
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_targets.extend(y.cpu().numpy())
        
    if scheduler is not None:
        scheduler.step()
        
    num_batches = len(dataloader)
    train_acc = accuracy_score(all_targets, all_preds)
    
    return total_loss / num_batches, cls_loss_total / num_batches, recon_loss_total / num_batches, train_acc


def validate_epoch(model, dataloader, device):
    """
    Validates model using scikit-learn metrics. No augmentation applied.
    """
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            
            # Disable masking during validation
            logits, _, _, _ = model(x, is_train=False)
            
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            
    # Calculate metrics
    acc = accuracy_score(all_targets, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='macro', zero_division=0)
    
    # Also calculate validation cross-entropy loss
    val_loss = 0.0
    criterion = nn.CrossEntropyLoss(reduction='sum')
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits, _, _, _ = model(x, is_train=False)
            val_loss += criterion(logits, y).item()
    val_loss /= len(dataloader.dataset)
    
    return val_loss, acc, precision, recall, f1


def save_plots(history, save_dir, variant_name="model"):
    """
    Saves comprehensive training plots for research paper figures.
    """
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history['train_loss']) + 1)
    
    # --- 1. Loss vs Epoch ---
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['train_loss'], label='Train Loss', linewidth=1.5)
    plt.plot(epochs, history['val_loss'], label='Val Loss', linewidth=1.5)
    plt.title(f'{variant_name} — Loss vs Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{variant_name}_loss_vs_epoch.png'), dpi=150)
    plt.close()
    
    # --- 2. Accuracy vs Epoch ---
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['val_acc'], label='Val Accuracy', linewidth=1.5)
    plt.title(f'{variant_name} — Accuracy vs Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{variant_name}_accuracy_vs_epoch.png'), dpi=150)
    plt.close()
    
    # --- 3. F1 Score vs Epoch ---
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['val_f1'], label='Val Macro F1', linewidth=1.5, color='green')
    plt.title(f'{variant_name} — Macro F1 vs Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Macro F1')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{variant_name}_f1_vs_epoch.png'), dpi=150)
    plt.close()
    
    # --- 4. Precision vs Epoch ---
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['val_prec'], label='Val Precision', linewidth=1.5, color='orange')
    plt.title(f'{variant_name} — Precision vs Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Precision')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{variant_name}_precision_vs_epoch.png'), dpi=150)
    plt.close()
    
    # --- 5. Recall vs Epoch ---
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['val_rec'], label='Val Recall', linewidth=1.5, color='red')
    plt.title(f'{variant_name} — Recall vs Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Recall')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{variant_name}_recall_vs_epoch.png'), dpi=150)
    plt.close()
    
    # --- 6. Train vs Validation Loss ---
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history['train_loss'], label='Train Loss', linewidth=1.5, color='blue')
    plt.plot(epochs, history['val_loss'], label='Validation Loss', linewidth=1.5, color='red', linestyle='--')
    plt.title(f'{variant_name} — Train vs Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{variant_name}_train_vs_validation_loss.png'), dpi=150)
    plt.close()
    
    # --- 7. Train vs Validation Accuracy ---
    if 'train_acc' in history:
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history['train_acc'], label='Train Accuracy', linewidth=1.5, color='blue')
        plt.plot(epochs, history['val_acc'], label='Validation Accuracy', linewidth=1.5, color='red', linestyle='--')
        plt.title(f'{variant_name} — Train vs Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{variant_name}_train_vs_validation_accuracy.png'), dpi=150)
        plt.close()
