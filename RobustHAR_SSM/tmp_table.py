import os, glob, pandas as pd
res = "| Model Variant | Best Val Accuracy | Best Val F1-Score |\n"
res += "|---|---|---|\n"
for f in glob.glob('results/metrics/*_metrics.csv'):
  try:
    df=pd.read_csv(f)
    if 'val_f1' in df.columns:
       idx=df['val_f1'].idxmax()
       name=os.path.basename(f).replace('_metrics.csv','').replace('_training','')
       res += f"| {name:<25} | {df.loc[idx, 'val_acc']:.4f} | {df.loc[idx, 'val_f1']:.4f} |\n"
  except Exception as e:
    pass
print(res)
