"""Plot actual student train/validation histories."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
fig,axes=plt.subplots(1,2,figsize=(11,4))
for name in ('lid-transfer-cnn-t2-a05','lid-transfer-dscnn-t4-a05','lid-transfer-old-head'):
    path=ROOT/'artifacts'/name/'learning.csv'
    with path.open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
    axes[0].plot([int(r['epoch']) for r in rows],[float(r['train_loss']) for r in rows],label=name)
    axes[1].plot([int(r['epoch']) for r in rows],[float(r['val_macro_f1']) for r in rows],label=name)
axes[0].set_title('Training objective (different alpha/T)');axes[1].set_title('Validation macro F1')
for ax in axes:ax.set_xlabel('Epoch');ax.grid(alpha=.2)
axes[1].legend(fontsize=7);fig.tight_layout()
out=ROOT/'reports/lid-transfer-1/learning-curves.png';out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=140)
