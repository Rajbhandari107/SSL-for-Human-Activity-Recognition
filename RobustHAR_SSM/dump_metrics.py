import os
import torch
import numpy as np
from dataset import load_dataset

if __name__ == '__main__':
    with open('metrics.txt', 'w', encoding='utf-8') as f:
        train, _ = load_dataset('uci', r'c:\Users\HP\Desktop\MAMBA\UCI HAR Dataset', 64, num_workers=0)
        _, test = load_dataset('wisdm', r'C:\Users\HP\Desktop\MAMBA\WISDM Dataset\WISDM_ar_v1.1', 64, num_workers=0)
        
        y_tr = torch.cat([y for _, y in train])
        y_te = torch.cat([y for _, y in test])
        
        f.write(f"UCI labels: {sorted(set(y_tr.numpy()))}\n")
        f.write(f"WISDM labels: {sorted(set(y_te.numpy()))}\n")
        
        x_tr, _ = next(iter(train))
        x_te, _ = next(iter(test))
        
        f.write(f"UCI scale: {x_tr[0, :5, 0].numpy()}\n")
        f.write(f"WISDM scale: {x_te[0, :5, 0].numpy()}\n")
