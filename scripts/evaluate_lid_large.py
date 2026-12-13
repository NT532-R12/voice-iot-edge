"""Evaluate a frozen research checkpoint; no test-driven tuning occurs here."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from edge.ai.language_id import build_lang_cnn
from scripts.train_lid_large import LABELS, waveform


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=int,choices=[1,2,3,4])
    p.add_argument('--threshold',type=float,default=.75)
    args=p.parse_args();torch.set_num_threads(2)
    start=time.perf_counter();ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if ckpt.get('frontend')!='energy_vad_100ms_preroll':raise ValueError('frontend mismatch')
    model=build_lang_cnn(ckpt['arch'],len(ckpt['labels'])).eval();model.load_state_dict(ckpt['state_dict'])
    load_ms=(time.perf_counter()-start)*1000;seconds=args.seconds or ckpt['seconds']
    rows=[json.loads(s) for s in args.manifest.read_text(encoding='utf8').splitlines() if s];details=[]
    for row in rows:
        start=time.perf_counter();x=waveform(row['audio'],seconds)
        with torch.no_grad():probs=torch.softmax(model(torch.from_numpy(x)[None,None,:]),-1).numpy()[0]
        idx=int(probs.argmax());pred=ckpt['labels'][idx];confidence=float(probs[idx])
        rejected=confidence<args.threshold or pred=='unknown'
        details.append({'file':row['audio'],'expected':row['language'],'predicted':pred,'confidence':confidence,
                        'rejected':rejected,'source_locale':row.get('source_locale',''),
                        'latency_ms':(time.perf_counter()-start)*1000})
    y=[LABELS.index(x['expected']) for x in details];pred=[LABELS.index(x['predicted']) for x in details]
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=list(range(4)),zero_division=0)
    ece=0.
    for lo in np.arange(0,1,.1):
        group=[r for r in details if lo<=r['confidence'] and (r['confidence']<lo+.1 or lo>.89 and r['confidence']<=1)]
        if group:ece+=len(group)/len(details)*abs(np.mean([r['expected']==r['predicted'] for r in group])-np.mean([r['confidence'] for r in group]))
    unknown=[r for r in details if r['expected']=='unknown'];known=[r for r in details if r['expected']!='unknown']
    times=[r['latency_ms'] for r in details]
    result={'n':len(y),'labels':LABELS,'accuracy':accuracy_score(y,pred),
        'known_language_accuracy':sum(r['expected']==r['predicted'] for r in known)/len(known) if known else None,
        'macro_precision':float(np.mean(precision)),'macro_recall':float(np.mean(recall)),
        'macro_f1':float(np.mean(f1)),'per_class':{k:{'precision':float(precision[i]),'recall':float(recall[i]),'f1':float(f1[i]),'n':int(support[i])} for i,k in enumerate(LABELS)},
        'confusion_matrix':confusion_matrix(y,pred,labels=list(range(4))).tolist(),'ece_10_bins':float(ece),'threshold':args.threshold,
        'unknown_false_accept_rate':sum(not r['rejected'] for r in unknown)/len(unknown) if unknown else None,
        'known_false_reject_rate':sum(r['rejected'] for r in known)/len(known) if known else None,
        'mean_ms':float(np.mean(times)),'p50_ms':float(np.percentile(times,50)),'p95_ms':float(np.percentile(times,95)),
        'p99_ms':float(np.percentile(times,99)),'load_ms':load_ms,'checkpoint_bytes':args.checkpoint.stat().st_size,
        'rss_after_mb':psutil.Process().memory_info().rss/1048576,'seconds':seconds}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    with (args.output/'details.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=details[0]);w.writeheader();w.writerows(details)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
