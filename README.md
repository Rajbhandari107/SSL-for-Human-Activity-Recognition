# SSL-for-Human-Activity-Recognition
# RobustHAR-Mamba: Efficient Wearable Sensor HAR

RobustHARMamba is a PyTorch implementation of Dynamics-Guided Cross-Modality Masked State Space Modeling for Robust Wearable Human Activity Recognition using Bidirectional Mamba (SSM).

## 📁 Project Structure

```
MAMBA/
├── README.md                    # This file
├── HARMamba_*.pdf              # Research papers
├── RobustHAR_SSM/              # Main codebase
│   ├── main.py                 # Full experiment pipeline
│   ├── train.py, pretrain.py   # Training scripts
│   ├── model.py                # RobustHARSSM model
│   ├── dataset.py              # Dataset loaders
│   ├── requirements.txt        # Dependencies
│   ├── results/                # Experiment outputs (models, plots, metrics)
│   └── ... (training utils)
├── UCI HAR Dataset/            # UCI HAR using smartphone sensors (6 channels)
│   ├── train/ & test/
│   │   ├── X_*.txt             # 561 features
│   │   ├── y_*.txt             # Labels (WALKING, SITTING, etc.)
│   │   └── subject_*.txt
│   └── Inertial Signals/       # Raw 3-axis accel/gyro (128 timesteps)
└── WISDM Dataset/              # WISDM accelerometer data
    └── WISDM_ar_v1.1/
        └── WISDM_ar_v1.1_raw.txt  # Walking, Jogging, etc.
```

**Note:** Datasets are **NOT** uploaded in this repository. You must download them:

### Datasets Setup
1. **UCI HAR Dataset** (Recommended): Download from [Kaggle](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) or [UCI](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
   - Extract to `UCI HAR Dataset/` matching the structure above.
2. **WISDM Dataset** (Cross-dataset eval): Download from [UCI](https://www.cis.fordham.edu/wisdm/dataset.php).
   - Place in `WISDM Dataset/WISDM_ar_v1.1/`.

Ensure folder structure matches exactly for `dataset.py` to load correctly.

## 🛠️ Environment Setup

**Python 3.10 required** for PyTorch compatibility.

```bash
# Option 1: Conda (recommended)
conda create -n robust-har python=3.10
conda activate robust-har
cd RobustHAR_SSM
pip install -r requirements.txt

# Option 2: venv
python -m venv robust-har-env
# Activate venv...
pip install -r requirements.txt
```

**Dependencies:** PyTorch, NumPy, Pandas, scikit-learn (see `RobustHAR_SSM/requirements.txt`).

## 🚀 Quick Start

Navigate to `RobustHAR_SSM/`:

```bash
cd RobustHAR_SSM
python main.py
```

This runs the **full two-stage pipeline**:
1. **Stage 1:** Masked Autoencoder Pretraining (SSM encoder)
2. **Stage 2:** Fine-tuning ablation variants (Base → Full model)
3. **Robustness eval** (missing sensors: 0-15%)
4. **Outputs:** Models, confusion matrices, plots, tables in `results/`.

### Common Commands
```bash
python main.py --debug_mode           # Quick test (small data, fast)
python main.py --skip_pretrain        # Skip pretraining (use existing checkpoint)
python main.py --train_dataset uci --test_dataset wisdm  # Cross-dataset eval
```

## 📊 Expected Results
- **UCI HAR:** ~92-95% F1 (full model)
- **Cross-dataset (WISDM test):** Robust to sensor noise/missing data
- Check `results/tables/ablation_results.csv` & `confusion_matrix_*.png`.

## Architecture
Bi-directional Mamba SSM with:
- Spectral fusion (frequency domain)
- Cross-product interactions
- Masked pretraining
- Robust to 15% sensor dropout.

See `architecture_diagram.md` & research PDFs for details.

## Results Visualization
Open `results/plots/` & `results/figures/` in browser/image viewer.

