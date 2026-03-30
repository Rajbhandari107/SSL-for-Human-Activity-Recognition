import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('results/metrics/final_run_metrics.csv')

plt.figure(figsize=(10, 5))

# Plot Losses
plt.subplot(1, 2, 1)
plt.plot(df['epoch'], df['train_loss'], label='Train Loss', color='blue')
plt.plot(df['epoch'], df['val_loss'], label='Val Loss', color='orange')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot F1 Score
plt.subplot(1, 2, 2)
plt.plot(df['epoch'], df['val_f1'], label='Validation F1', color='green')
plt.title('Validation F1 Score Progress')
plt.xlabel('Epoch')
plt.ylabel('F1 Score')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/training_curve.png')
print("Successfully saved training_curve.png")
