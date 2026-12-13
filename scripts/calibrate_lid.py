"""Choose confidence threshold using validation predictions only."""
import argparse
import csv
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-details',type=Path,required=True)
    p.add_argument('--max-far',type=float,default=.05)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    with args.validation_details.open(encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
    unknown=[r for r in rows if r['expected']=='unknown']; known=[r for r in rows if r['expected']!='unknown']
    if not unknown or not known:raise ValueError('Need labeled known and unknown validation examples')
    values=sorted({0.,1.000001}|{float(r['confidence']) for r in rows})
    candidates=[]
    for threshold in values:
        accept=lambda r: r['predicted']!='unknown' and float(r['confidence'])>=threshold
        far=sum(accept(r) for r in unknown)/len(unknown);frr=sum(not accept(r) for r in known)/len(known)
        if far<=args.max_far:candidates.append({'threshold':threshold,'val_far':far,'val_frr':frr})
    best=min(candidates,key=lambda x:(x['val_frr'],x['threshold']))
    best.update(max_far_target=args.max_far,n_known=len(known),n_unknown=len(unknown),
                note='validation only; threshold selection does not establish deployment safety')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(best,indent=2),encoding='utf8')
    print(json.dumps(best,indent=2))

if __name__=='__main__':main()
