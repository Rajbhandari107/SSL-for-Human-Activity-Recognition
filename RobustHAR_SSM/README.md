# RobustHARMamba

PyTorch implementation of "Dynamics-Guided Cross-Modality Masked State Space Modeling for Robust Wearable Human Activity Recognition".

## Environment Setup (Required)

To avoid dependency conflicts, please create a dedicated virtual environment with Python 3.10.
This setup is required for maximum compatibility with PyTorch.

### Option 1: Conda (Preferred)
```bash
conda create -n har-mamba python=3.10
conda activate har-mamba

# Install the dependencies
pip install -r requirements.txt
```

### Option 2: venv
```bash
python3.10 -m venv har-mamba-env
source har-mamba-env/bin/activate

# Install the dependencies
pip install -r requirements.txt
```

## Dataset Configuration

The model trains on the UCI Human Activity Recognition Dataset.
Please ensure you have the dataset placed at the root directory of this project in the following structure:
```
UCI HAR Dataset/
├── train/
│   ├── Inertial Signals/
│   ├── X_train.txt
│   ├── y_train.txt
│   └── subject_train.txt
├── test/
...
```

## Running the Model

Once your environment is active and data is in place, you can start the training process:

```bash
python main.py
```
