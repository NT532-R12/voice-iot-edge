"""Audit class balance, provenance, formats, durations and cross-split audio hashes."""
import argparse
import collections
import hashlib
import json
import sys
import wave
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.train_lid_large import read_and_validate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/lid-fleurs-large/manifests')
    p.add_argument('--output',type=Path,default=ROOT/'reports/lid-large-1/dataset-validation.json')
    a=p.parse_args();rows=read_and_validate(a.data);owner={};errors=[];summary={}
    for split,items in rows.items():
        durations=collections.defaultdict(list);loc=collections.Counter();hashes=set()
        for index,item in enumerate(items):
            path=Path(item['audio']); digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes:errors.append(f'within split exact duplicate {split} {path}')
            hashes.add(digest);prev=owner.setdefault(digest,split)
            if prev!=split:errors.append(f'cross-split exact duplicate {prev} {split} {path}')
            with wave.open(str(path),'rb') as f:
                if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(16000,1,2):errors.append(f'wrong format {path}')
                durations[item['language']].append(f.getnframes()/f.getframerate())
            loc[(item['language'],item.get('source_locale',''))]+=1
            if index and index%1000==0:print('audit',split,index,'/',len(items),flush=True)
        summary[split]={'total':len(items),'classes':{k:len(v) for k,v in durations.items()},
            'locales':{f'{k[0]}:{k[1]}':v for k,v in loc.items()},
            'duration_seconds':{k:{'min':round(min(v),3),'p50':round(float(np.median(v)),3),'p95':round(float(np.percentile(v,95)),3),'max':round(max(v),3)} for k,v in durations.items()}}
    result={'splits':summary,'error_count':len(errors),'errors':errors[:30],
            'speaker_disjoint_evidence':'FLEURS official split assertion; individual speaker IDs not released',
            'unknown_limit':'unsupported French, German, Spanish speech; synthetic challenges separate'}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    if errors:raise SystemExit(1)

if __name__=='__main__':main()
