import os
import torch
import numpy as np
import pandas as pd
import argparse
from sklearn.metrics import confusion_matrix
from dataset import load_dataset
from model import RobustHARSSM

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def estimate_macs(model, input_size=(1, 128, 6), device='cpu'):
    """
    Very rough estimation of FLOPs using a dummy forward pass and thop if available,
    otherwise returns a string.
    """
    dummy_input = torch.randn(input_size).to(device)
    try:
        from thop import profile
        macs, params = profile(model, inputs=(dummy_input, False), verbose=False)
        return f"{macs / 1e6:.2f} M"
    except ImportError:
        return "Install 'thop' for exact FLOPs"

def measure_latency(model, input_size=(1, 128, 6), device='cpu', num_runs=100):
    model.eval()
    dummy_input = torch.randn(input_size).to(device)
    
    # Warm up
    with torch.no_grad():
        for _ in range(10):
            model(dummy_input, is_train=False)
            
    start_time = time.time()
    with torch.no_grad():
        for _ in range(num_runs):
            model(dummy_input, is_train=False)
    
    end_time = time.time()
    avg_latency_ms = ((end_time - start_time) / num_runs) * 1000
    return avg_latency_ms

def simulate_corruption(x, missing_rate, method='random'):
    """
    Corrupts the input tensor `x` [B, 128, 6] with a given missing_rate (0.0 to 1.0).
    """
    if missing_rate == 0.0:
        return x
        
    x_corrupt = x.clone()
    B, T, C = x.shape
    device = x.device
    
    if method == 'random':
        # Random masking of individual elements based on missing rate
        mask = torch.rand((B, T, C), device=device) < missing_rate
        x_corrupt[mask] = 0.0
    elif method == 'segment':
        # Drop a continuous segment
        mask_length = int(T * missing_rate)
        for b in range(B):
            start = np.random.randint(0, T - mask_length)
            x_corrupt[b, start:start+mask_length, :] = 0.0
    elif method == 'channel':
        # Drop random channels per sample proportional to missing_rate
        num_channels_to_drop = max(1, int(C * missing_rate))
        for b in range(B):
            channels = np.random.choice(C, num_channels_to_drop, replace=False)
            x_corrupt[b, :, channels] = 0.0
            
    return x_corrupt

def evaluate_robustness(model, dataloader, device, missing_rates=[0.0, 0.05, 0.10, 0.15], method='random'):
    model.eval()
    results = {}
    
    for rate in missing_rates:
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for x, y in dataloader:
                x, y = x.to(device), y.to(device)
                
                # Apply Corruption
                x_corrupt = simulate_corruption(x, missing_rate=rate, method=method)
                
                logits = model(x_corrupt, mode='classify', is_train=False)
                preds = torch.argmax(logits, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y.cpu().numpy())
                
        # Calculate Macro F1
        from sklearn.metrics import f1_score
        f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
        results[f"{int(rate*100)}% Missing"] = f1
        
    return results

def generate_confusion_matrix(model, dataloader, device, save_path='results/confusion_matrix.png'):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x, mode='classify', is_train=False)
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            
    cm = confusion_matrix(all_targets, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Walking', 'WalkingUp', 'WalkingDown', 'Sitting', 'Standing', 'Laying'],
                yticklabels=['Walking', 'WalkingUp', 'WalkingDown', 'Sitting', 'Standing', 'Laying'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix - Full RobustHAR-SSM')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def run_evaluations(train_dataset="uci", test_dataset="wisdm", train_dir=r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset', test_dir=r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        train_loader, _ = load_dataset(name=train_dataset, root_dir=train_dir, batch_size=64)
        _, test_loader = load_dataset(name=test_dataset, root_dir=test_dir, batch_size=64)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return
        
    print(f"\n=== Cross-Dataset Diagnostics ===")
    
    # Extract complete tensors from loaders
    X_train_list, y_train_list = [], []
    for x, y in train_loader:
        X_train_list.append(x)
        y_train_list.append(y)
    X_train = torch.cat(X_train_list, dim=0)
    y_train = torch.cat(y_train_list, dim=0)
    
    X_test_list, y_test_list = [], []
    for x, y in test_loader:
        X_test_list.append(x)
        y_test_list.append(y)
    X_test = torch.cat(X_test_list, dim=0)
    y_test = torch.cat(y_test_list, dim=0)
    
    # 1. Label consistency check
    print("Train labels:", sorted(set(y_train.numpy())))
    print("Test labels:", sorted(set(y_test.numpy())))
    
    # 2. Input scale verification before norm
    print(f"[{train_dataset.upper()}] sample 0 (first 5 timesteps, channel 0):", X_train[0][:5, 0].numpy())
    print(f"\nEvaluating UCI -> WISDM Zero-Shot...")
    
    # 2. Extract strictly UCI training stats for standardization baseline
    train_mean = X_train.mean(dim=(0, 1), keepdim=True)
    train_std = X_train.std(dim=(0, 1), keepdim=True) + 1e-8
    
    # 3. Apply physics scaling to testing dataset bounds
    if test_dataset.lower() == 'wisdm':
        # Remove gravity before normalization (simple high-pass over temporal window)
        test_loader.dataset.data[:, :, :3] = test_loader.dataset.data[:, :, :3] - test_loader.dataset.data[:, :, :3].mean(dim=1, keepdim=True)
        # Note: Do not divide by 9.8 since Z-score matching handles raw dynamic magnitude
    
    # Apply standard distribution exact matching using explicit UCI rules
    test_loader.dataset.data = (test_loader.dataset.data - train_mean.squeeze()) / train_std.squeeze()
    
    # Scale checking
    print("\n=== Scale Check ===")
    print("UCI mean:", X_train.mean().item(), "std:", X_train.std().item())
    wisdm_scaled = test_loader.dataset.data
    print("WISDM mean:", wisdm_scaled.mean().item(), "std:", wisdm_scaled.std().item())
    
    # Select specific explicitly named model weights (Supervised, Base, Proposed)
    models_to_evaluate = {
        "Base Model": "results/checkpoints/best_Variant_A_Base.pth",
        "Proposed": "results/checkpoints/best_Variant_D_Full.pth"
    }

    # If the user passed explicitly via args, we test that ONLY
    if hasattr(args, 'model_path') and args.model_path:
        models_to_evaluate = {"Target Checkpoint": args.model_path}
    
    print("\n=== Cross-Dataset Results (UCI -> WISDM) ===")
    
    for display_name, rel_path in models_to_evaluate.items():
        model_path = os.path.join(os.getcwd(), rel_path) # Assuming checkpoints are relative to current working directory
        if os.path.exists(model_path):
            # Enforce num_classes=5 for retrained testing
            model = RobustHARSSM(embedding_dim=192, expand=1, use_spectral_fusion=True, use_cross_product=True, num_classes=5)
            model.to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            print(f"Model loaded successfully: {display_name}")
            
            all_preds = []
            all_targets = []
            
            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(device), y.to(device)
                    # The mode is classify to return logits
                    logits = model(x, mode='classify', is_train=False)
                    preds = torch.argmax(logits, dim=1)
                    
                    all_preds.extend(preds.cpu().numpy())
                    all_targets.extend(y.cpu().numpy())
                    
            from sklearn.metrics import accuracy_score, f1_score
            acc = accuracy_score(all_targets, all_preds) * 100
            f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0) * 100
            
            print(f"{display_name.ljust(10)}: Accuracy = {acc:.1f}%, F1 = {f1:.1f}%")
            print(f"Unique predictions shape: {logits.shape}, predictions: {np.unique(all_preds, return_counts=True)}")
        else:
            print(f"{display_name.ljust(10)}: [Checkpoint not found: {model_path}]")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dataset', type=str, default='uci', choices=['uci', 'wisdm'])
    parser.add_argument('--test_dataset', type=str, default='wisdm', choices=['uci', 'wisdm'])
    parser.add_argument('--train_data_dir', type=str, default=r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset')
    parser.add_argument('--test_data_dir', type=str, default=r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1')
    args = parser.parse_args()
    
    if args.test_dataset == 'uci' and args.test_data_dir == r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1':
        args.test_data_dir = r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset'
        
    run_evaluations(train_dataset=args.train_dataset, test_dataset=args.test_dataset, train_dir=args.train_data_dir, test_dir=args.test_data_dir)
