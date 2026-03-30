import torch
import numpy as np
from dataset import load_dataset
from model import RobustHARSSM

print("=== Step 1: Loading Datasets (Sanity Check) ===")
uci_train, uci_test = load_dataset('uci', r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset', 64)
wisdm_train, wisdm_test = load_dataset('wisdm', r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1', 64)

X_train = uci_train.dataset.data
y_train = uci_train.dataset.labels
X_wisdm = wisdm_test.dataset.data
y_wisdm = wisdm_test.dataset.labels

print("Train labels (UCI):", sorted(set(y_train.numpy())))
print("Test labels (WISDM):", sorted(set(y_wisdm.numpy())))

print("\n=== Step 2: Normalization (Scale Check) ===")
# Gravity mismatch fix on WISDM
X_wisdm[:, :, :3] = X_wisdm[:, :, :3] - X_wisdm[:, :, :3].mean(dim=1, keepdim=True)

# UCI normalisation basis
mean = X_train.mean()
std = X_train.std() + 1e-8

X_train = (X_train - mean) / std
X_wisdm = (X_wisdm - mean) / std

print("UCI train mean:", X_train.mean().item(), "| std:", X_train.std().item())
print("WISDM test mean:", X_wisdm.mean().item(), "| std:", X_wisdm.std().item())

print("\n=== Step 3: Model 5-Class Output Check ===")
model = RobustHARSSM(num_classes=5, embedding_dim=192)
model.eval()
print("Model instantiated successfully with 5 classes")

with torch.no_grad():
    x, y = next(iter(uci_train))
    x = (x - mean) / std
    outputs = model(x, mode='classify', is_train=False)
    print("outputs.shape (should be [batch, 5]):", outputs.shape)
    
    preds = torch.argmax(outputs, dim=1).numpy()
    print("Unique predictions on random weights:", np.unique(preds, return_counts=True))
