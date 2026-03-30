import torch
from dataset import load_dataset
from model import RobustHARSSM

train, _ = load_dataset('uci', r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset', 64)
_, test = load_dataset('wisdm', r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1', 64)

# Fix WISDM scaling to match UCI domain (Body Acc in g)
test.dataset.data[:, :, :3] = (test.dataset.data[:, :, :3] - test.dataset.data[:, :, :3].mean(dim=1, keepdim=True)) / 9.80665

model = RobustHARSSM(embedding_dim=192, expand=1, use_spectral_fusion=True, use_cross_product=True)
model.load_state_dict(torch.load('results/checkpoints/best_Variant_D_Full.pth', map_location='cpu'), strict=False)
model.eval()

preds = []
targs = []
with torch.no_grad():
    for x, y in test:
        preds.extend(torch.argmax(model(x, mode='classify'), dim=1).numpy())
        targs.extend(y.numpy())

from sklearn.metrics import accuracy_score
print("Accuracy after gravity removal:", accuracy_score(targs, preds) * 100)
