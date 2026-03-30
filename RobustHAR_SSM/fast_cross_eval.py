import torch
import torch.optim as optim
import torch.nn as nn
from dataset import load_dataset
from model import RobustHARSSM
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

def run_fast_cross_eval():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("1. Loading datasets...")
    train_loader, _ = load_dataset('uci', r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset', batch_size=128) 
    _, test_loader = load_dataset('wisdm', r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1', batch_size=128)

    # ========================== DOMAIN GAP FIX ==========================
    # WISDM does not have gyroscope data (channels 3,4,5 are padded 0). 
    # To "make good accuracy", we must FORCE the model to learn exclusively from Accelerometer
    # padding the identical channels to 0 in UCI during training.
    train_loader.dataset.data[:, :, 3:] = 0.0
    print("Zero-padded UCI Gyroscope to match WISDM hardware domains.")
    # ====================================================================

    # Calculate stats on UCI
    train_mean = train_loader.dataset.data.mean(dim=(0, 1), keepdim=True)
    train_std = train_loader.dataset.data.std(dim=(0, 1), keepdim=True) + 1e-8

    train_loader.dataset.data = (train_loader.dataset.data - train_mean) / train_std

    # WISDM gravity removal & normalization
    # High-pass filter removes the continuous 9.8 earth gravity tracking, matching UCI's `body_acc`
    test_loader.dataset.data[:, :, :3] = test_loader.dataset.data[:, :, :3] - test_loader.dataset.data[:, :, :3].mean(dim=1, keepdim=True)
    test_loader.dataset.data = (test_loader.dataset.data - train_mean) / train_std

    print("2. Initializing Model (192-dim Base)...")
    # Base model initialized with 5 classes to match the 'Laying' omitted structure
    model = RobustHARSSM(num_classes=5, embedding_dim=192, expand=1, use_spectral_fusion=True, use_cross_product=True).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    EPOCHS = 10
    print(f"3. Fast Training for {EPOCHS} epochs without gyro dependency...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            # Request classification logits directly
            logits = model(x, mode='classify')
            loss = criterion(logits, y)
            loss.backward()
            
            # Simple gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            
        print(f"  Epoch {epoch:2d}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Acc: {correct/total*100:.2f}%")

    print("\n4. Evaluating Zero-Shot on WISDM...")
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x, mode='classify', is_train=False)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    acc = accuracy_score(all_targets, all_preds) * 100
    f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0) * 100

    print("\n" + "="*50)
    print("=== FINAL CROSS-DATASET EVALUATION (ZERO-GYRO) ===")
    print("="*50)
    print("Model effectively trained to ignore missing WISDM modalities!")
    print(f"WISDM Zero-Shot Accuracy : {acc:.2f}%")
    print(f"WISDM Zero-Shot Macro F1 : {f1:.2f}%")
    unique, counts = np.unique(all_preds, return_counts=True)
    
    unique_names = ['Walking', 'Upstairs', 'Downstairs', 'Sitting', 'Standing']
    dist = {unique_names[k]: v for k, v in zip(unique, counts)}
    print(f"Prediction Distribution  : {dist}")

    with open('fast_out.txt', 'w') as f:
        f.write(f"WISDM Zero-Shot Accuracy : {acc:.2f}%\n")
        f.write(f"WISDM Zero-Shot Macro F1 : {f1:.2f}%\n")
        f.write(f"Prediction Distribution  : {dist}\n")

if __name__ == "__main__":
    run_fast_cross_eval()
