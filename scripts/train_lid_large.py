"""Train LID on official FLEURS train/val with cached features; test is never used here."""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, Dataset

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from edge.ai.language_id import build_lang_cnn
LABELS=('en','ja','vi','unknown')


class AugmentedWaveforms(Dataset):
    """Train-only waveform perturbations; validation remains cached and fixed."""
    def __init__(self, rows, seconds): self.rows,self.seconds=rows,seconds
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row=self.rows[i];a=waveform(row['audio'],self.seconds);n=len(a)
        speed=random.uniform(.9,1.1);m=max(1,int(n/speed))
        a=np.interp(np.linspace(0,n-1,m),np.arange(n),a).astype(np.float32)
        if len(a)>n:
            offset=random.randint(0,len(a)-n);a=a[offset:offset+n]
        else:
            shift=random.randint(0,min(3200,n-len(a)));a=np.pad(a,(shift,n-len(a)-shift))
        a*=random.uniform(.7,1.2)
        if random.random()<.3:
            delay=random.randint(80,1000);a[delay:]+=.2*a[:-delay].copy()
        if random.random()<.5:a+=np.random.normal(0,.003,size=n).astype(np.float32)
        return torch.from_numpy(np.clip(a,-1,1))[None,:],LABELS.index(row['language'])


def waveform(path, seconds):
    with wave.open(str(path),'rb') as f:
        if (f.getframerate(),f.getnchannels(),f.getsampwidth()) != (16000,1,2):raise ValueError(f'bad WAV {path}')
        data=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
    if not len(data): raise ValueError(f'empty WAV {path}')
    # Energy-based VAD approximation: 20 ms frames, relative threshold, 100 ms pre-roll.
    frame=320; n=(len(data)+frame-1)//frame
    pad=np.pad(data,(0,n*frame-len(data))); rms=np.sqrt(np.mean(pad.reshape(n,frame)**2,axis=1))
    active=np.flatnonzero(rms >= max(.003,float(rms.max())*.05))
    if len(active):
        start=max(0,int(active[0])*frame-1600);end=min(len(data),(int(active[-1])+1)*frame+1600)
        data=data[start:end]
    size=int(seconds*16000); data=data[:size]
    return np.pad(data,(0,size-len(data)))


def read_and_validate(folder):
    rows={};ids={};audio_ids={};speakers={}
    for split,expected in [('train','train'),('val','dev'),('test','test')]:
        file=folder/(split+'.jsonl')
        rows[split]=[json.loads(x) for x in file.read_text(encoding='utf8').splitlines() if x]
        if set(r['language'] for r in rows[split])!=set(LABELS):raise ValueError(f'{split} missing classes')
        for row in rows[split]:
            source=row.get('source','')
            if not (source=='google/fleurs' or source.startswith('commonvoice:')) or row.get('official_split')!=expected:raise ValueError('invalid source/split')
            if source.startswith('commonvoice:'):
                speaker=row.get('speaker_id')
                if not speaker:raise ValueError('Common Voice requires speaker_id')
                if speakers.setdefault((source,speaker),split)!=split:raise ValueError('speaker overlap across splits')
            key=(source,row.get('source_locale'),row.get('original_file'))
            owner=audio_ids.setdefault(key,split)
            if owner!=split:raise ValueError(f'audio metadata overlap {key}')
            sentence=row.get('sentence_id')
            if not sentence:raise ValueError('missing sentence ID')
            owner=ids.setdefault((source,str(sentence)),split)
            if owner!=split:raise ValueError(f'FLORES sentence ID {sentence} appears in {owner} and {split}')
    return rows


def features(rows, frontend, device, seconds, cache_path):
    # Cache key covers manifest content, preprocessing version and duration.
    h=hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode())
    for row in rows:
        stat=Path(row['audio']).stat()
        h.update(f'{stat.st_size}:{stat.st_mtime_ns}'.encode())
    sig=h.hexdigest()
    cache_path.mkdir(parents=True,exist_ok=True)
    target=cache_path/f'{sig[:16]}-{seconds}s-vad1.npz'
    if target.exists():
        loaded=np.load(target);return loaded['x'],loaded['y']
    xs=[];ys=[]
    for offset in range(0,len(rows),32):
        group=rows[offset:offset+32]
        wave_batch=np.stack([waveform(r['audio'],seconds) for r in group])
        with torch.no_grad(): spec=frontend._to_log_mel(torch.from_numpy(wave_batch[:,None,:]).to(device)).cpu().numpy()
        xs.append(spec.astype(np.float16));ys.extend(LABELS.index(r['language']) for r in group)
        if offset%512==0:print('cache',target.name,offset,'/',len(rows),flush=True)
    x=np.concatenate(xs);y=np.array(ys,dtype=np.int64)
    np.savez_compressed(target,x=x,y=y)
    return x,y


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/lid-fleurs-large/manifests')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=ROOT/'data/lid-fleurs-large/feature-cache')
    p.add_argument('--arch',choices=['2d','groupnorm','dscnn'],default='2d')
    p.add_argument('--seconds',type=int,choices=[1,2,3,4],default=4)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--augment',action='store_true',help='Train-only waveform jitter/noise/speed/echo and SpecAugment; val fixed')
    p.add_argument('--smoke-report',type=Path,default=ROOT/'artifacts/lid-debug-vad1/smoke.json')
    args=p.parse_args()
    if args.output.exists():raise SystemExit('Output exists: choose a fresh path')
    if not args.smoke_report.is_file(): raise SystemExit('Run the VAD-frontend smoke-overfit first')
    smoke=json.loads(args.smoke_report.read_text(encoding='utf8'))
    if not smoke.get('pass') or smoke.get('frontend')!='energy_vad_100ms_preroll':
        raise SystemExit('VAD-frontend smoke-overfit did not pass')
    rows=read_and_validate(args.data)
    if not torch.cuda.is_available():raise SystemExit('CUDA required')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(2);device=torch.device('cuda')
    model=build_lang_cnn(args.arch,4).to(device); model.eval()
    arrays={s:features(rows[s],model,device,args.seconds,args.cache) for s in ('train','val')}
    datasets={s:TensorDataset(torch.from_numpy(arrays[s][0]),torch.from_numpy(arrays[s][1])) for s in arrays}
    if args.augment:datasets['train']=AugmentedWaveforms(rows['train'],args.seconds)
    loaders={s:DataLoader(datasets[s],batch_size=args.batch_size,shuffle=s=='train') for s in datasets}
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=3)
    scaler=torch.amp.GradScaler('cuda');loss_fn=nn.CrossEntropyLoss()
    args.output.mkdir(parents=True); best=-1.; stale=0;history=[]
    for epoch in range(1,args.epochs+1):
        model.train();losses=[]
        for x,y in loaders['train']:
            x,y=x.to(device,dtype=torch.float32),y.to(device);optimizer.zero_grad()
            if args.augment:
                with torch.no_grad():x=model._to_log_mel(x)
                for dim,width in ((2,5),(3,20)):
                    width=min(width,x.shape[dim]);start=random.randrange(x.shape[dim]-width+1)
                    if dim==2:x[:,:,start:start+width,:]=0
                    else:x[:,:,:,start:start+width]=0
            with torch.autocast('cuda',dtype=torch.float16): logits=model.classifier(model.features(x));loss=loss_fn(logits,y)
            scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            scaler.step(optimizer);scaler.update();losses.append(float(loss.detach()))
        model.eval();ys=[];pred=[];val_losses=[]
        with torch.no_grad():
            for x,y in loaders['val']:
                x,y=x.to(device,dtype=torch.float32),y.to(device);logits=model.classifier(model.features(x))
                val_losses.append(float(loss_fn(logits,y)));pred.extend(logits.argmax(-1).cpu().tolist());ys.extend(y.cpu().tolist())
        f1=f1_score(ys,pred,labels=list(range(4)),average='macro',zero_division=0)
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'val_loss':float(np.mean(val_losses)),
                        'val_accuracy':accuracy_score(ys,pred),'val_macro_f1':f1,'lr':optimizer.param_groups[0]['lr']})
        print(json.dumps(history[-1]),flush=True);scheduler.step(f1)
        if f1>best:
            best=f1;stale=0
            torch.save({'arch':args.arch,'labels':LABELS,'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},
                'frontend':'energy_vad_100ms_preroll','seconds':args.seconds,'seed':args.seed,'best_val_macro_f1':best},args.output/'best.pt')
        else:stale+=1
        with (args.output/'learning.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
        if stale>=args.patience:print('early stopping',flush=True);break
    (args.output/'run.json').write_text(json.dumps({'labels':LABELS,'best_val_macro_f1':best,'params':vars(args)},default=str,indent=2),encoding='utf8')
    print('done',args.output,'best_val_macro_f1',best,flush=True)

if __name__=='__main__':main()
