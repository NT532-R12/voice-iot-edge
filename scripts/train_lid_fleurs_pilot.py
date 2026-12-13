"""Train a small FLEURS official-split pilot; never use the output as a production checkpoint."""
import argparse
import copy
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.ai.language_id import TARGET_SAMPLES, build_lang_cnn

LABELS = ('en', 'ja', 'vi', 'unknown')
SPLITS = {'train': 'train', 'val': 'dev', 'test': 'test'}


class AudioSet(Dataset):
    def __init__(self, rows, train): self.rows, self.train = rows, train
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        item = self.rows[i]
        with wave.open(item['audio'], 'rb') as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2): raise ValueError('WAV format')
            a = np.frombuffer(f.readframes(f.getnframes()), dtype='<i2').astype(np.float32) / 32768
        if self.train:
            speed = random.uniform(.9, 1.1)
            target = max(1, int(len(a)/speed))
            a = np.interp(np.linspace(0, len(a)-1, target), np.arange(len(a)), a).astype(np.float32)
            if random.random() < .3:
                delay = random.randint(80, 1000); a[delay:] += .25 * a[:-delay].copy()
            a = a * random.uniform(.65, 1.15)
        if len(a) > TARGET_SAMPLES:
            offset = random.randint(0, len(a)-TARGET_SAMPLES) if self.train else 0
            a = a[offset:offset+TARGET_SAMPLES]
        else:
            lead = random.randint(0, min(3200, TARGET_SAMPLES-len(a))) if self.train else 0
            a = np.pad(a, (lead, TARGET_SAMPLES-len(a)-lead))
        if self.train and random.random() < .5:
            a += np.random.normal(0, .003, size=a.shape).astype(np.float32)
        return torch.from_numpy(np.clip(a,-1,1)).unsqueeze(0), LABELS.index(item['language'])


def forward(model, x, augmented):
    spec = model._to_log_mel(x)
    if augmented:
        # Frequency and time masks apply only while training.
        for dim, width in ((2, 5), (3, 20)):
            size = min(width, spec.shape[dim]); start = random.randrange(spec.shape[dim]-size+1)
            if dim == 2: spec[:, :, start:start+size, :] = 0
            else: spec[:, :, :, start:start+size] = 0
    return model.classifier(model.features(spec))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest-dir', type=Path, default=ROOT/'data/lid-fleurs-pilot/manifests')
    p.add_argument('--output', type=Path, default=ROOT/'artifacts/lid-fleurs-pilot')
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--arch', choices=['2d', 'dscnn'], default='2d')
    p.add_argument('--batch-size', type=int, default=16)
    args = p.parse_args()
    if args.output.exists(): raise SystemExit(f'Output exists; choose a new directory: {args.output}')
    rows = {}; seen = {}
    for split, official in SPLITS.items():
        rows[split] = [json.loads(s) for s in (args.manifest_dir/f'{split}.jsonl').read_text(encoding='utf8').splitlines() if s]
        if {r['language'] for r in rows[split]} != set(LABELS): raise ValueError(f'{split}: missing classes')
        for r in rows[split]:
            if r.get('source') != 'google/fleurs' or r.get('official_split') != official: raise ValueError('invalid provenance')
            digest = hashlib.sha256(Path(r['audio']).read_bytes()).hexdigest()
            prev = seen.setdefault(digest, split)
            if prev != split: raise ValueError(f'duplicate audio across {prev}/{split}')
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable; pilot requires workstation GPU')
    torch.set_num_threads(2); device = torch.device('cuda')
    model = build_lang_cnn(args.arch, num_classes=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    loss_fn = nn.CrossEntropyLoss(); loaders = {s: DataLoader(AudioSet(rows[s], s=='train'), batch_size=args.batch_size, shuffle=s=='train') for s in SPLITS}
    best = -1.; state = None; history = []; args.output.mkdir(parents=True)
    print('device', torch.cuda.get_device_name(0), 'counts', {s:len(rows[s]) for s in SPLITS}, flush=True)
    for epoch in range(1, args.epochs+1):
        model.train(); losses=[]
        for x,y in loaders['train']:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(); loss=loss_fn(forward(model,x,True),y); loss.backward(); optimizer.step(); losses.append(loss.item())
        model.eval(); ys=[]; ps=[]
        with torch.no_grad():
            for x,y in loaders['val']:
                pred = model(x.to(device)).argmax(-1).cpu().tolist(); ps.extend(pred); ys.extend(y.tolist())
        score = f1_score(ys,ps,labels=list(range(4)),average='macro',zero_division=0)
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'val_macro_f1':score,'val_accuracy':accuracy_score(ys,ps)})
        print(history[-1],flush=True)
        if score > best: best=score; state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state); model.eval(); ys=[]; ps=[]
    with torch.no_grad():
        for x,y in loaders['test']:
            ps.extend(model(x.to(device)).argmax(-1).cpu().tolist()); ys.extend(y.tolist())
    torch.save({'arch':args.arch,'state_dict':{k:v.cpu() for k,v in state.items()},'labels':LABELS,'best_val_macro_f1':best}, args.output/'language_cnn_pilot.pt')
    with (args.output/'learning.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=history[0]);w.writeheader();w.writerows(history)
    result={'labels':LABELS,'n':len(ys),'accuracy':accuracy_score(ys,ps),
            'macro_f1':f1_score(ys,ps,labels=list(range(4)),average='macro',zero_division=0),
            'confusion_matrix':confusion_matrix(ys,ps,labels=list(range(4))).tolist(),
            'note':'official FLEURS split only; individual speaker IDs unavailable; French-only unknown'}
    (args.output/'test_metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__ == '__main__': main()
