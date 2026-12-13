"""GPU smoke-overfit on balanced training-only clips; does not touch validation/test."""
import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.ai.language_id import EdgeLanguageIdentifier, TARGET_SAMPLES, build_lang_cnn
from scripts.train_lid_fleurs_pilot import AudioSet, LABELS, forward


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=ROOT/'data/lid-fleurs-pilot/manifests/train.jsonl')
    p.add_argument('--output', type=Path, default=ROOT/'artifacts/lid-debug-1')
    p.add_argument('--samples-per-class', type=int, default=4)
    p.add_argument('--epochs', type=int, default=120)
    p.add_argument('--vad-frontend', action='store_true')
    args = p.parse_args()
    if args.output.exists(): raise SystemExit('Output exists; choose a new directory')
    rows = [json.loads(s) for s in args.manifest.read_text(encoding='utf8').splitlines() if s]
    selected = [r for label in LABELS for r in [x for x in rows if x['language']==label][:args.samples_per_class]]
    if len(selected) != len(LABELS)*args.samples_per_class: raise ValueError('Insufficient samples')
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42); torch.set_num_threads(2)
    dataset = AudioSet(selected, False)
    if args.vad_frontend:
        from scripts.train_lid_large import waveform
        x = torch.from_numpy(np.stack([waveform(row['audio'],4) for row in selected])[:,None,:]).cuda()
    else:
        x = torch.stack([dataset[i][0] for i in range(len(dataset))]).cuda()
    y = torch.tensor([dataset[i][1] for i in range(len(dataset))], device='cuda')
    model = build_lang_cnn('2d', 4).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    loss_fn = nn.CrossEntropyLoss(); history=[]; args.output.mkdir(parents=True)
    grad_norm = None
    for epoch in range(1,args.epochs+1):
        model.train(); optimizer.zero_grad(); logits=forward(model,x,False); loss=loss_fn(logits,y); loss.backward()
        if grad_norm is None:
            grad_norm = float(torch.linalg.vector_norm(torch.stack([q.grad.detach().norm() for q in model.parameters() if q.grad is not None])).item())
        train_acc=(logits.detach().argmax(-1)==y).float().mean().item()
        optimizer.step()
        model.eval()
        with torch.no_grad(): eval_logits=model(x); eval_loss=loss_fn(eval_logits,y).item(); eval_acc=(eval_logits.argmax(-1)==y).float().mean().item()
        history.append({'epoch':epoch,'loss':loss.item(),'train_accuracy':train_acc,'eval_loss':eval_loss,'eval_accuracy':eval_acc})
        if epoch == 1 or epoch % 10 == 0 or eval_acc == 1:
            print(f'epoch={epoch} loss={loss.item():.4f} train_acc={train_acc:.3f} eval_acc={eval_acc:.3f}', flush=True)
        if train_acc==1 and eval_acc==1: break
    with (args.output/'smoke.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=history[0]); w.writeheader(); w.writerows(history)
    report={'samples':len(selected),'class_counts':dict(Counter(r['language'] for r in selected)),
        'labels':LABELS,'gradient_norm_first':grad_norm,'epochs':len(history),'final':history[-1],
        'pass':history[-1]['train_accuracy']==1 and history[-1]['eval_accuracy']==1,
        'frontend':'energy_vad_100ms_preroll' if args.vad_frontend else 'legacy',
        'notes':'fixed train samples only; augment disabled; no claim about generalization'}
    (args.output/'smoke.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False),flush=True)
    if not report['pass']: raise SystemExit('SMOKE FAILED: exact train and eval fit not achieved')

if __name__ == '__main__': main()
