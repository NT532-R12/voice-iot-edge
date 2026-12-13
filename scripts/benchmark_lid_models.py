"""Compare language checkpoints on the supplied manifest; no training or device control."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.ai.language_id import EdgeLanguageIdentifier


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    rows=[json.loads(s) for s in a.manifest.read_text(encoding='utf8').splitlines() if s]
    t=time.perf_counter(); model=EdgeLanguageIdentifier(str(a.model)); load_ms=(time.perf_counter()-t)*1000
    if model._model is None: raise SystemExit('model did not load')
    details=[]
    for item in rows:
        start=time.perf_counter(); label,confidence=model.predict(Path(item['audio'])); duration=(time.perf_counter()-start)*1000
        details.append({'audio':item['audio'],'expected':item['language'],'predicted':label or 'unknown',
                        'confidence':confidence,'latency_ms':duration})
    labels=['en','ja','vi','unknown']; y=[x['expected'] for x in details]; yp=[x['predicted'] for x in details]
    times=[x['latency_ms'] for x in details]; selected=[x for x in labels if x in y]
    stats={'n':len(y),'labels':labels,'accuracy':accuracy_score(y,yp),'macro_f1_present_classes':f1_score(y,yp,labels=selected,average='macro',zero_division=0),
           'confusion_matrix':confusion_matrix(y,yp,labels=labels).tolist(),
           'load_ms':load_ms,'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),
           'model_bytes':a.model.stat().st_size,'parameter_count':sum(p.numel() for p in model._model.parameters()),
           'rss_after_mb':psutil.Process().memory_info().rss/1048576,'threads':a.threads}
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
    with (a.output/'details.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=details[0]);w.writeheader();w.writerows(details)
    print(json.dumps(stats,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
