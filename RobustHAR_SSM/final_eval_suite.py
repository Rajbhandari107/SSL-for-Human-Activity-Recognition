import os
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.manifold import TSNE
from dataset import get_dataloaders
from model import RobustHARSSM

def simulate_corruption(x, missing_rate):
    """Corrupts the input tensor dropping a continuous segment."""
    if missing_rate == 0.0:
        return x
    x_corrupt = x.clone()
    B, T, C = x.shape
    mask_length = int(T * missing_rate)
    for b in range(B):
        start = np.random.randint(0, m_max := max(1, T - mask_length))
        x_corrupt[b, start:start+mask_length, :] = 0.0
    return x_corrupt

def evaluate_robustness(model, dataloader, device, missing_rates=[0.0, 0.05, 0.10, 0.15]):
    model.eval()
    results = {}
    for rate in missing_rates:
        all_preds, all_targets = [], []
        with torch.no_grad():
            for x, y in dataloader:
                x_corrupt = simulate_corruption(x, rate).to(device)
                logits = model(x_corrupt, mode='classify')
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y.numpy())
        f1 = precision_recall_fscore_support(all_targets, all_preds, average='macro', zero_division=0)[2]
        results[f"{int(rate*100)}% Missing"] = f1
    return results

def run_evaluations():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running Final Evaluations on: {device}")
    
    root_dir = r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset'
    _, test_loader = get_dataloaders(root_dir=root_dir, batch_size=64)
    
    os.makedirs('results/figures', exist_ok=True)
    
    # 1. Load Model
    model = RobustHARSSM(
        embedding_dim=192,
        num_ssm_layers=4,
        use_spectral_fusion=True,
        use_cross_product=True,
    ).to(device)
    
    ckpt = 'results/checkpoints/best_final_run.pth'
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location=device))
        print("Loaded best final test checkpoint.")
    else:
        print(f"Checkpoint {ckpt} not found! Cannot evaluate.")
        return

    # 2. Final Metrics and Confusion Matrix
    model.eval()
    all_preds, all_targets, all_features = [], [], []
    with torch.no_grad():
        for x, y in test_loader:
            x_device = x.to(device)
            # Forward pass for metrics
            logits = model(x_device, mode='classify')
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.numpy())
            
            # Forward pass to extract features
            x_tokens, _, _, _ = model._encode(x_device, apply_mask=False)
            cls_feat = x_tokens[:, 0, :]
            attn_feat = model.attn_pool(x_tokens[:, 1:, :])
            combined = torch.cat([cls_feat, attn_feat], dim=-1)
            all_features.append(combined.cpu().numpy())

    acc = accuracy_score(all_targets, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='macro', zero_division=0)
    print(f"\nFinal Test Metrics:\nAccuracy:  {acc:.4f}\nPrecision: {prec:.4f}\nRecall:    {rec:.4f}\nF1-Score:  {f1:.4f}")

    # Confusion matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Walking', 'WalkingUp', 'WalkingDown', 'Sitting', 'Standing', 'Laying'],
                yticklabels=['Walking', 'WalkingUp', 'WalkingDown', 'Sitting', 'Standing', 'Laying'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix - Final Run')
    plt.tight_layout()
    plt.savefig('results/figures/confusion_matrix.png')
    plt.close()

    # 3. TSNE Visualizations
    print("Generating t-SNE Feature Visualization...")
    features_concat = np.concatenate(all_features, axis=0)
    tsne = TSNE(n_components=2, random_state=42)
    features_2d = tsne.fit_transform(features_concat)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=all_targets, cmap='viridis', alpha=0.7)
    plt.legend(handles=scatter.legend_elements()[0], labels=['Walking', 'WalkingUp', 'WalkingDown', 'Sitting', 'Standing', 'Laying'])
    plt.title('t-SNE Feature Visualization of Final Encoded Space')
    plt.tight_layout()
    plt.savefig('results/figures/tsne_features.png')
    plt.close()

    # 4. Robustness Curve
    print("Generating Robustness Curve...")
    rates = [0.0, 0.05, 0.10, 0.15]
    robustness_res = evaluate_robustness(model, test_loader, device, missing_rates=rates)
    print(robustness_res)
    
    plt.figure(figsize=(8, 5))
    plt.plot([r*100 for r in rates], list(robustness_res.values()), marker='o', linewidth=2, color='darkred')
    plt.title('Robustness Profile (Segment Missing)')
    plt.xlabel('Missing Data %')
    plt.ylabel('Macro F1 Score')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/figures/robustness_curve.png')
    plt.close()

if __name__ == '__main__':
    run_evaluations()
