import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# Label mapping for WISDM
WISDM_LABEL_MAP = {
    'Walking': 0,
    'Jogging': 0,      # Merge Jogging with Walking
    'Upstairs': 1,
    'Downstairs': 2,
    'Sitting': 3,
    'Standing': 4
}

class UCIHARDataset(Dataset):
    """
    Custom PyTorch Dataset for loading the raw UCI HAR Dataset.
    Loads data from the 'Inertial Signals' folders and returns tensors of shape [batch_size, 128, 6].
    """
    def __init__(self, root_dir: str, split: str = 'train'):
        """
        Args:
            root_dir (str): Root directory of the dataset (e.g., /path/to/UCI HAR Dataset).
            split (str): 'train' or 'test'.
        """
        self.root_dir = root_dir
        self.split = split
        
        # Paths
        split_dir = os.path.join(self.root_dir, self.split)
        inertial_dir = os.path.join(split_dir, 'Inertial Signals')
        
        # Verify directory exists
        if not os.path.exists(inertial_dir):
            raise FileNotFoundError(f"Could not find {inertial_dir}. Please ensure UCI HAR Dataset is correctly structured.")
        
        # Define the exact order of the 6 modalities
        self.modality_files = [
            f'body_acc_x_{self.split}.txt',
            f'body_acc_y_{self.split}.txt',
            f'body_acc_z_{self.split}.txt',
            f'body_gyro_x_{self.split}.txt',
            f'body_gyro_y_{self.split}.txt',
            f'body_gyro_z_{self.split}.txt'
        ]
        
        # Load the signals
        self.data = self._load_signals(inertial_dir)
        
        # Load the labels
        labels_path = os.path.join(split_dir, f'y_{self.split}.txt')
        if not os.path.exists(labels_path):
            raise FileNotFoundError(f"Could not find labels file: {labels_path}")
        
        self.labels = self._load_labels(labels_path)
        
        # Remove label 5 (Laying) to match WISDM's 5-class structure
        mask = self.labels != 5
        self.data = self.data[mask]
        self.labels = self.labels[mask]
        
        # Prevent silent misalignment
        assert len(self.data) == len(self.labels), "Mismatch between data samples and labels count after masking."
        print(f"Loaded {len(self.data)} samples for {self.split} split.")

    def _load_signals(self, inertial_dir):
        """
        Loads the 6 txt files and stacks them along the channel dimension.
        Each sample should become 128 x 6.
        """
        signals = []
        for file_name in self.modality_files:
            file_path = os.path.join(inertial_dir, file_name)
            # Read space-delimited text files
            df = pd.read_csv(file_path, header=None, delim_whitespace=True)
            signals.append(df.values)
            
        # signals is a list of 6 arrays, each of shape (num_samples, 128)
        # We want to stack them to (num_samples, 128, 6)
        # np.dstack stacks along the 3rd axis
        stacked_signals = np.dstack(signals)
        return torch.tensor(stacked_signals, dtype=torch.float32)

    def _load_labels(self, labels_path):
        """
        Loads the y_*.txt files. Note that activity labels are 1-6 in UCI HAR.
        We shift them to 0-5 for standard PyTorch CrossEntropyLoss.
        """
        df = pd.read_csv(labels_path, header=None, delim_whitespace=True)
        # Shift 1-indexed labels to 0-indexed
        labels = df.values.flatten() - 1
        return torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # We return the tensor of shape (128, 6) and the label scalar
        return self.data[idx], self.labels[idx]

class WISDMDataset(Dataset):
    """
    Custom PyTorch Dataset for loading the raw WISDM Dataset.
    Loads data from WISDM_ar_v1.1_raw.txt, segments into windows of 128,
    and zero-pads gyroscope channels to output shape [batch_size, 128, 6].
    """
    def __init__(self, root_dir: str, split: str = 'train', window_size: int = 128, overlap: float = 0.5):
        self.root_dir = root_dir
        self.window_size = window_size
        self.overlap = overlap
        self.split = split
        
        file_path = os.path.join(self.root_dir, 'WISDM_ar_v1.1_raw.txt')
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Could not find {file_path}. Ensure it is inside {self.root_dir}.")
            
        self.data, self.labels = self._load_and_preprocess(file_path)
        
        # Simple split: 80% train, 20% test
        split_idx = int(0.8 * len(self.data))
        if self.split == 'train':
            self.data = self.data[:split_idx]
            self.labels = self.labels[:split_idx]
        elif self.split == 'test':
            self.data = self.data[split_idx:]
            self.labels = self.labels[split_idx:]
            
        print(f"Loaded {len(self.data)} samples for WISDM {self.split} split.")

    def _load_and_preprocess(self, file_path):
        records = []
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip().rstrip(';')
                if not line: continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) == 6:
                    records.append(parts)
                    
        df = pd.DataFrame(records, columns=['user', 'activity', 'timestamp', 'x', 'y', 'z'])
        df['timestamp'] = pd.to_numeric(df['timestamp'], errors='coerce')
        df['x'] = pd.to_numeric(df['x'], errors='coerce')
        df['y'] = pd.to_numeric(df['y'], errors='coerce')
        df['z'] = pd.to_numeric(df['z'], errors='coerce')
        df.dropna(inplace=True)
        
        # VERY CRITICAL: Sort by timestamp per user to ensure time-order is mathematically preserved!
        df.sort_values(by=['user', 'timestamp'], inplace=True)
        df.reset_index(drop=True, inplace=True)
        
        df = df[df['activity'].isin(WISDM_LABEL_MAP.keys())].copy()
        df['label'] = df['activity'].map(WISDM_LABEL_MAP)
        
        step_size = int(self.window_size * (1.0 - self.overlap))
        if step_size < 1: step_size = 1
        
        segments = []
        labels_list = []
        
        for user, user_df in df.groupby('user'):
            user_data = user_df[['x', 'y', 'z']].values
            user_labels = user_df['label'].values
            
            for i in range(0, len(user_data) - self.window_size + 1, step_size):
                window_data = user_data[i : i + self.window_size]
                window_labels = user_labels[i : i + self.window_size]
                
                # Mode label
                unique, counts = np.unique(window_labels, return_counts=True)
                label = unique[np.argmax(counts)]
                
                segments.append(window_data)
                labels_list.append(label)
                
        segments = np.array(segments, dtype=np.float32)
        labels_list = np.array(labels_list, dtype=np.int64)
        
        N, T, C = segments.shape
        padded_segments = np.zeros((N, T, 6), dtype=np.float32)
        padded_segments[:, :, :3] = segments
        
        return torch.tensor(padded_segments), torch.tensor(labels_list)

    def __len__(self):
        return len(self.data)
        
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def load_wisdm(root_dir: str, batch_size: int = 64, num_workers: int = 4):
    """
    Helper function to create train and test DataLoaders for WISDM dataset.
    """
    train_dataset = WISDMDataset(root_dir=root_dir, split='train')
    test_dataset = WISDMDataset(root_dir=root_dir, split='test')
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers, 
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    return train_loader, test_loader

def load_dataset(name: str, root_dir: str, batch_size: int = 64, num_workers: int = 4):
    """
    Unified datasets loader.
    """
    top_name = name.lower()
    if top_name == "uci":
        train_dataset = UCIHARDataset(root_dir=root_dir, split='train')
        test_dataset = UCIHARDataset(root_dir=root_dir, split='test')
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=num_workers, 
            drop_last=True
        )
        
        test_loader = DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers
        )
        return train_loader, test_loader
        
    elif top_name == "wisdm":
        return load_wisdm(root_dir, batch_size, num_workers)
    else:
        raise ValueError(f"Unknown dataset name: {name}")

def get_dataloaders(root_dir: str, batch_size: int = 64, num_workers: int = 4):
    """
    Legacy helper function to maintain backward compatibility.
    Defaults to UCI HAR Dataset.
    """
    return load_dataset(name="uci", root_dir=root_dir, batch_size=batch_size, num_workers=num_workers)
