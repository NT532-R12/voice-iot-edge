"""Frozen ECAPA embeddings and a four-class linear probe; research only."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.train_lid_large import LABELS,read_and_validate,waveform

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    if a.output.exists():raise SystemExit('choose new output')
    a.output.mkdir(parents=True);torch.set_num_threads(2)
    source=(ROOT/'data/lid-teacher-ecapa').resolve()
    m=EncoderClassifier.from_hparams(source=str(source),savedir=str(a.output.resolve()/'loaded'),overrides={'pretrained_path':str(source)},local_strategy=LocalStrategy.COPY,run_opts={'device':a.device})
    data=read_and_validate(ROOT/'data/lid-fleurs-large/manifests'); xs={};ys={}
    for split in ('train','val'):
        out=[];rows=data[split]
        for pos in range(0,len(rows),32):
            x=torch.from_numpy(np.stack([waveform(r['audio'],4) for r in rows[pos:pos+32]])).to(a.device)
            with torch.inference_mode():emb=m.encode_batch(x).reshape(len(x),-1).cpu().numpy()
            out.append(emb)
            if pos%512==0:print(split,pos,'/',len(rows),flush=True)
        xs[split]=np.concatenate(out);ys[split]=np.array([LABELS.index(r['language']) for r in rows])
        np.savez_compressed(a.output/(split+'-embeddings.npz'),x=xs[split],y=ys[split])
    model=LogisticRegression(C=1.,max_iter=1000,random_state=42);model.fit(xs['train'],ys['train']);pred=model.predict(xs['val'])
    result={'val_accuracy':float(accuracy_score(ys['val'],pred)),'val_macro_f1':float(f1_score(ys['val'],pred,labels=range(4),average='macro')),'confusion_matrix':confusion_matrix(ys['val'],pred,labels=range(4)).tolist(),'labels':LABELS,'note':'frozen teacher plus linear classifier; no test selection'}
    np.savez(a.output/'probe.npz',coef=model.coef_,intercept=model.intercept_,classes=model.classes_)
    (a.output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
