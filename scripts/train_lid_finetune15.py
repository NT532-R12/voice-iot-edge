"""Phase 1.5 research-only continuation; no test data is used for tuning."""
import argparse, csv, json, random, sys, wave
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import scripts.train_lid_large as base
from edge.ai.language_id import build_lang_cnn

def legacy(path,seconds):
    with wave.open(str(path),'rb') as f:
        if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(16000,1,2):raise ValueError('WAV format')
        x=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
    n=16000*seconds;return np.pad(x[:n],(0,max(0,n-len(x))))

def masked_kd(logits, target, labels, temperature, threshold):
    confidence,index=target.max(-1)
    weight=torch.where((index==labels)&(confidence>=threshold),confidence,torch.zeros_like(confidence))
    soft=torch.softmax(target.clamp_min(1e-9).log()/temperature,-1)
    divergence=torch.nn.functional.kl_div(torch.log_softmax(logits.float()/temperature,-1),soft,reduction='none').sum(-1)
    return (divergence*weight).sum()/weight.sum().clamp_min(1),weight

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'artifacts/lid-transfer-old-head/best.pt')
    p.add_argument('--teacher',type=Path,default=ROOT/'reports/lid-transfer-1/train-cache/predictions.jsonl')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--frontend',choices=['vad','legacy'],default='vad')
    p.add_argument('--lr',type=float,default=3e-5);p.add_argument('--weight-decay',type=float,default=1e-4);p.add_argument('--dropout',type=float,default=.3)
    p.add_argument('--alpha',type=float,default=0);p.add_argument('--temperature',type=float,default=2);p.add_argument('--teacher-min',type=float,default=.8)
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--patience',type=int,default=5);p.add_argument('--freeze-epochs',type=int,default=2)
    a=p.parse_args()
    if a.output.exists():raise SystemExit('Use a new output directory')
    if a.frontend!='vad' and a.alpha>0:raise SystemExit('Teacher cache uses VAD waveform; refusing mismatched frontend')
    torch.manual_seed(42);random.seed(42);np.random.seed(42);torch.set_num_threads(2)
    if not torch.cuda.is_available():raise SystemExit('CUDA required')
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    if ck.get('arch')!='2d' or tuple(ck.get('labels',()))!=base.LABELS or ck.get('frontend')!='energy_vad_100ms_preroll':raise ValueError('checkpoint incompatible')
    rows=base.read_and_validate(ROOT/'data/lid-fleurs-large/manifests')
    records=[json.loads(s) for s in a.teacher.read_text(encoding='utf8').splitlines() if s]
    if len(records)!=len(rows['train']) or any(r['file']!=s['audio'] or r['expected']!=s['language'] for r,s in zip(records,rows['train'])):raise ValueError('teacher cache mismatch')
    probs=np.array([r['probs'] for r in records],np.float32)
    if probs.shape!=(len(records),4) or not np.allclose(probs.sum(1),1,atol=1e-4):raise ValueError('bad probabilities')
    model=build_lang_cnn('2d',4).cuda();model.load_state_dict(ck['state_dict']);model.classifier[1].p=a.dropout
    if a.frontend=='legacy':base.waveform=legacy
    arrays={s:base.features(rows[s],model,torch.device('cuda'),4,ROOT/'data'/('lid-phase15-cache-'+a.frontend)) for s in ('train','val')}
    dl=DataLoader(TensorDataset(torch.from_numpy(arrays['train'][0]),torch.from_numpy(arrays['train'][1]),torch.from_numpy(probs)),batch_size=64,shuffle=True)
    vl=DataLoader(TensorDataset(torch.from_numpy(arrays['val'][0]),torch.from_numpy(arrays['val'][1])),batch_size=64)
    opt=torch.optim.AdamW([{'params':model.features.parameters(),'lr':a.lr*.2},{'params':model.classifier.parameters(),'lr':a.lr}],weight_decay=a.weight_decay)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=2,factor=.5);scaler=torch.amp.GradScaler('cuda')
    a.output.mkdir(parents=True);best=-1;stale=0;history=[]
    for epoch in range(1,a.epochs+1):
        model.train();frozen=epoch<=a.freeze_epochs
        for param in model.features.parameters():param.requires_grad_(not frozen)
        if frozen:model.features.eval()
        losses=[];used=[]
        for x,y,t in dl:
            x,y,t=x.cuda().float(),y.cuda(),t.cuda();opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):z=model.classifier(model.features(x));ce=torch.nn.functional.cross_entropy(z,y)
            kd,w=masked_kd(z,t,y,a.temperature,a.teacher_min)
            loss=(1-a.alpha)*ce+a.alpha*a.temperature*a.temperature*kd
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();losses.append(loss.item());used.append((w>0).float().mean().item())
        model.eval();ys=[];pred=[];vls=[]
        with torch.inference_mode():
            for x,y in vl:
                z=model.classifier(model.features(x.cuda().float()));vls.append(torch.nn.functional.cross_entropy(z,y.cuda()).item());ys.extend(y.tolist());pred.extend(z.argmax(-1).cpu().tolist())
        score=f1_score(ys,pred,labels=range(4),average='macro',zero_division=0);scheduler.step(score)
        row={'epoch':epoch,'train_loss':float(np.mean(losses)),'val_loss':float(np.mean(vls)),'val_macro_f1':score,'teacher_eligible_fraction':float(np.mean(used))};history.append(row);print(json.dumps(row),flush=True)
        if score>best:
            best=score;stale=0;torch.save({'arch':'2d','labels':base.LABELS,'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'frontend':'energy_vad_100ms_preroll' if a.frontend=='vad' else 'legacy_raw_crop','seconds':4,'best_val_macro_f1':score},a.output/'best.pt');(a.output/'confusion.json').write_text(json.dumps(confusion_matrix(ys,pred,labels=range(4)).tolist()),encoding='utf8')
        else:stale+=1
        with (a.output/'learning.csv').open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(history)
        if stale>=a.patience:break
    (a.output/'run.json').write_text(json.dumps({'best_val_macro_f1':best,'args':vars(a)},default=str,indent=2),encoding='utf8')
if __name__=='__main__':main()
