"""Plot completed LID runs from their CSV learning histories."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
runs=[('CNN 3e-4','lid-large-cnn-lr3e4-seed42'),('GroupNorm 1e-3','lid-large-gn-lr1e3-seed42'),
      ('DS-CNN 1e-4','lid-large-ds-lr1e4-seed42'),('CNN aug 3e-4','lid-large-cnn-aug-lr3e4-seed42')]
fig,axes=plt.subplots(1,3,figsize=(15,4))
for label,folder in runs:
    path=ROOT/'artifacts'/folder/'learning.csv'
    if not path.exists():continue
    with path.open(encoding='utf8') as f:rows=list(csv.DictReader(f))
    x=[int(r['epoch']) for r in rows]
    axes[0].plot(x,[float(r['train_loss']) for r in rows],label=label)
    axes[1].plot(x,[float(r['val_loss']) for r in rows],label=label)
    axes[2].plot(x,[float(r['val_macro_f1']) for r in rows],label=label)
axes[0].set(xlabel='Epoch',ylabel='Cross-entropy',title='Training loss')
axes[1].set(xlabel='Epoch',ylabel='Cross-entropy',title='Validation loss')
axes[2].set(xlabel='Epoch',ylabel='Macro F1',title='Validation macro F1',ylim=(0,1))
for ax in axes:ax.grid(alpha=.3);ax.legend(fontsize=8)
fig.suptitle('FLEURS 4-class experiment; test not used for model selection');fig.tight_layout()
out=ROOT/'reports/lid-large-1';out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/'learning-curves.png',dpi=160)
print(out/'learning-curves.png')
