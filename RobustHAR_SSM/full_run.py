import os
import sys
import subprocess

def run():
    print("="*60)
    print("Starting Full Execution Pipeline")
    print("="*60)
    
    # 1. Pretraining (200 epochs)
    print("\n[1/3] Running Masked Autoencoder Pretraining (200 Epochs)...")
    pretrain_cmd = ["python", "-u", "pretrain.py", "--epochs", "200"]
    result = subprocess.run(pretrain_cmd)
    if result.returncode != 0:
        print("Pretraining failed!")
        sys.exit(1)
        
    # 2. Finetuning (100 epochs)
    print("\n[2/3] Running Supervised Finetuning (100 Epochs)...")
    finetune_cmd = ["python", "-u", "finetune.py", "--epochs", "100", "--variant_name", "final_run"]
    result = subprocess.run(finetune_cmd)
    if result.returncode != 0:
        print("Finetuning failed!")
        sys.exit(1)

    print("\n[3/3] Running Extended Robustness Evaluation...")
    eval_cmd = ["python", "-u", "final_eval_suite.py"]
    result = subprocess.run(eval_cmd)
    if result.returncode != 0:
        print("Evaluation failed!")
        sys.exit(1)

    print("\nFull Pipeline Completed Successfully!")

if __name__ == "__main__":
    run()
