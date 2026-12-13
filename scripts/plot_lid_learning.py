"""Plot saved learning curves for the two LID pilot runs."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
fig,axes=plt.subplots(1,2,figsize=(10,4))
for label,folder in [('CNN 2D','lid-fleurs-pilot'),('DS-CNN','lid-fleurs-pilot-dscnn')]:
    with (ROOT/'artifacts'/folder/'learning.csv').open(encoding='utf8') as f: rows=list(csv.DictReader(f))
    epochs=[int(x['epoch']) for x in rows]
    axes[0].plot(epochs,[float(x['train_loss']) for x in rows],marker='o',label=label)
    axes[1].plot(epochs,[float(x['val_macro_f1']) for x in rows],marker='o',label=label)
axes[0].set(title='Train loss',xlabel='Epoch',ylabel='Cross-entropy')
axes[1].set(title='Validation macro F1',xlabel='Epoch',ylabel='Macro F1',ylim=(0,1))
for ax in axes: ax.grid(alpha=.3);ax.legend()
fig.suptitle('FLEURS pilot: 400 training, 120 validation clips');fig.tight_layout()
out=ROOT/'reports/stt-lid-optimization';out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/'lid_learning_curves.png',dpi=160)
print(out/'lid_learning_curves.png')
