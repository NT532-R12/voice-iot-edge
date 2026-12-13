"""Research training on train split only; select by validation macro F1."""
import argparse, csv, json, random, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from edge.ai.language_id import build_lang_cnn
from scripts.train_lid_large import LABELS, features, read_and_validate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT/'data/lid-fleurs-large/manifests')
    p.add_argument('--teacher',type=Path,default=ROOT/'reports/lid-transfer-1/train-cache/predictions.jsonl')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arch',choices=['2d','dscnn'],default='2d')
    p.add_argument('--init-old',type=Path)
    p.add_argument('--alpha',type=float,default=.5);p.add_argument('--temperature',type=float,default=2)
    p.add_argument('--lr',type=float,default=.0003);p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--patience',type=int,default=7);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.output.exists():raise SystemExit('choose new output')
    if a.temperature<=0 or not 0<=a.alpha<=1:raise ValueError('invalid distillation parameters')
    torch.manual_seed(a.seed); np.random.seed(a.seed);random.seed(a.seed);torch.set_num_threads(2)
    if not torch.cuda.is_available():raise SystemExit('GPU required')
    rows=read_and_validate(a.data); teacher=[json.loads(s) for s in a.teacher.read_text(encoding='utf8').splitlines() if s]
    if len(teacher)!=len(rows['train']) or any(x['file']!=y['audio'] or x['expected']!=y['language'] for x,y in zip(teacher,rows['train'])):raise ValueError('teacher cache/manifest mismatch')
    probs=np.asarray([t['probs'] for t in teacher],np.float32)
    if probs.shape!=(len(teacher),4) or not np.allclose(probs.sum(1),1,atol=1e-4):raise ValueError('teacher probability layout')
    model=build_lang_cnn(a.arch,4).cuda()
    if a.init_old:
        ck=torch.load(a.init_old,map_location='cpu',weights_only=False)
        if ck.get('arch')!='2d' or tuple(ck.get('labels',()))!=LABELS[:3] or a.arch!='2d':raise ValueError('incompatible checkpoint/labels')
        state=ck['state_dict']; new=model.state_dict();
        for k,v in state.items():
            if k in ('classifier.4.weight','classifier.4.bias'):new[k][:3]=v
            else:new[k]=v
        model.load_state_dict(new)
    arrays={s:features(rows[s],model,torch.device('cuda'),4,ROOT/'data/lid-fleurs-large/feature-cache') for s in ('train','val')}
    train=TensorDataset(torch.from_numpy(arrays['train'][0]),torch.from_numpy(arrays['train'][1]),torch.from_numpy(probs))
    val=TensorDataset(torch.from_numpy(arrays['val'][0]),torch.from_numpy(arrays['val'][1]))
    dl=DataLoader(train,batch_size=64,shuffle=True);vl=DataLoader(val,batch_size=64)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.0001);sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',patience=3)
    scaler=torch.amp.GradScaler('cuda');a.output.mkdir(parents=True);history=[];best=-1;stale=0
    for epoch in range(1,a.epochs+1):
        model.train();losses=[]
        for x,y,t in dl:
            x,y,t=x.cuda().float(),y.cuda(),t.cuda();opt.zero_grad()
            with torch.autocast('cuda',dtype=torch.float16):z=model.classifier(model.features(x));ce=torch.nn.functional.cross_entropy(z,y)
            # Temperature is applied after summing the 107 posterior classes into four classes.
            T=a.temperature; target=torch.softmax(torch.log(t.clamp_min(1e-9))/T,dim=-1)
            kl=torch.nn.functional.kl_div(torch.log_softmax(z.float()/T,dim=-1),target,reduction='batchmean')
            loss=(1-a.alpha)*ce+a.alpha*T*T*kl
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update();losses.append(loss.item())
        model.eval();ys=[];ps=[];vls=[]
        with torch.inference_mode():
            for x,y in vl:
                z=model.classifier(model.features(x.cuda().float()));vls.append(torch.nn.functional.cross_entropy(z,y.cuda()).item());ys.extend(y.tolist());ps.extend(z.argmax(-1).cpu().tolist())
        score=f1_score(ys,ps,labels=range(4),average='macro',zero_division=0);sched.step(score)
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'val_ce':float(np.mean(vls)),'val_macro_f1':score})
        print(json.dumps(history[-1]),flush=True)
        if score>best:
            best=score;stale=0;torch.save({'arch':a.arch,'labels':LABELS,'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'frontend':'energy_vad_100ms_preroll','seconds':4,'best_val_macro_f1':score},a.output/'best.pt')
        else:stale+=1
        with (a.output/'learning.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
        if stale>=a.patience:break
    (a.output/'run.json').write_text(json.dumps({'best_val_macro_f1':best,'config':vars(a)},default=str,indent=2),encoding='utf8')

if __name__=='__main__':main()
