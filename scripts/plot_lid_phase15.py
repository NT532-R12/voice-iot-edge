"""Draw validation curves from completed phase 1.5 runs."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
fig,ax=plt.subplots(figsize=(10,5))
for path in sorted((ROOT/'artifacts').glob('lid-phase15-*/learning.csv')):
    with path.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
    if rows:ax.plot([int(r['epoch']) for r in rows],[float(r['val_macro_f1']) for r in rows],label=path.parent.name.removeprefix('lid-phase15-'))
ax.set(xlabel='Epoch',ylabel='Validation macro F1',title='Phase 1.5 validation');ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2);fig.tight_layout()
out=ROOT/'reports/lid-phase15-plots';out.mkdir(parents=True,exist_ok=True);fig.savefig(out/'learning-curves.png',dpi=150)
