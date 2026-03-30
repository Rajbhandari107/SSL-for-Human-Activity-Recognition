import subprocess
import sys
import os

def run_experiment():
    print("=" * 60)
    print("Starting Dynamics-Guided Masking Trial")
    print("=" * 60)
    
    # 1. Run Pretraining (30 epochs)
    print("\n[1/2] Running Masked Autoencoder Pretraining (30 Epochs)...")
    pretrain_cmd = ["python", "pretrain.py", "--epochs", "30"]
    result = subprocess.run(pretrain_cmd)
    if result.returncode != 0:
        print("Pretraining failed!")
        sys.exit(1)
        
    # 2. Run Finetuning (20 epochs)
    print("\n[2/2] Running Supervised Finetuning (20 Epochs)...")
    finetune_cmd = ["python", "finetune.py", "--epochs", "20", "--variant_name", "dynamics_guided_test"]
    result = subprocess.run(finetune_cmd)
    if result.returncode != 0:
        print("Finetuning failed!")
        sys.exit(1)

    print("\nExperiment Trial Completed Successfully!")

if __name__ == "__main__":
    run_experiment()
