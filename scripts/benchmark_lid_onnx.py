"""Benchmark exported ONNX classifier head with the existing torch log-mel frontend."""
import argparse
import csv
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from edge.ai.language_id import TARGET_SAMPLES, EdgeLanguageIdentifier


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--onnx',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2)
    model=EdgeLanguageIdentifier(str(a.checkpoint))
    if model._model is None: raise SystemExit('Checkpoint failed to load')
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    start=time.perf_counter();session=ort.InferenceSession(str(a.onnx),sess_options=opts,providers=['CPUExecutionProvider']);load=(time.perf_counter()-start)*1000
    rows=[json.loads(x) for x in a.manifest.read_text(encoding='utf8').splitlines() if x];out=[]
    for item in rows:
        start=time.perf_counter()
        with wave.open(item['audio'],'rb') as f: values=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
        values=np.pad(values[:TARGET_SAMPLES],(0,max(0,TARGET_SAMPLES-len(values))))
        with torch.no_grad(): features=model._model._to_log_mel(torch.from_numpy(values)[None,None,:]).numpy()
        logits=session.run(None,{'log_mel':features})[0]; label=model.labels[int(np.argmax(logits))]
        out.append({'expected':item['language'],'predicted':label,'latency_ms':(time.perf_counter()-start)*1000})
    labels=['en','ja','vi','unknown'];y=[r['expected'] for r in out];yp=[r['predicted'] for r in out];times=[r['latency_ms'] for r in out]
    result={'n':len(y),'accuracy':accuracy_score(y,yp),'macro_f1':f1_score(y,yp,labels=labels,average='macro',zero_division=0),
        'labels':labels,'confusion_matrix':confusion_matrix(y,yp,labels=labels).tolist(),
        'mean_ms':float(np.mean(times)),'p95_ms':float(np.percentile(times,95)),
        'session_load_ms':load,'onnx_head_bytes':a.onnx.stat().st_size,'rss_after_mb':psutil.Process().memory_info().rss/1048576,
        'note':'ONNX classifier head only; includes PyTorch log-mel frontend in timing; RSS process includes both runtimes'}
    a.output.mkdir(parents=True,exist_ok=True);(a.output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    with (a.output/'details.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
