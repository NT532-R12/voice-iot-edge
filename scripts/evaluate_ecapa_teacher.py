"""Research-only ECAPA evaluation; never executes commands or uses test for tuning."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_lid_large import waveform, LABELS


def aggregate(log_probs, labels):
    """Sum posterior mass across the 104 non-target languages."""
    codes = [v.split(':', 1)[0] for _, v in sorted(labels.items())]
    indices = [codes.index(c) for c in ('en', 'ja', 'vi')]
    probs = torch.softmax(log_probs, dim=-1)
    known = probs[:, indices]
    return torch.cat((known, (1 - known.sum(-1, keepdim=True)).clamp(0, 1)), dim=-1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--model', type=Path, default=ROOT/'data/lid-teacher-ecapa')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seconds', type=int, choices=[1, 2, 3, 4], default=4)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--threshold', type=float, default=0.0)
    a = p.parse_args()
    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    torch.set_num_threads(2)
    started = time.perf_counter()
    m = EncoderClassifier.from_hparams(source=str(a.model.resolve()), savedir=str((a.output/'loaded').resolve()),
        overrides={'pretrained_path': str(a.model.resolve())}, local_strategy=LocalStrategy.COPY,
        run_opts={'device': a.device})
    load = time.perf_counter()-started
    rows = [json.loads(line) for line in a.manifest.read_text(encoding='utf8').splitlines() if line]
    result = []
    for pos in range(0, len(rows), a.batch):
        batch = rows[pos:pos+a.batch]
        start = time.perf_counter()
        x = torch.from_numpy(np.stack([waveform(r['audio'], a.seconds) for r in batch])).to(a.device)
        with torch.inference_mode():
            logits = m.classify_batch(x)[0]
            probs = aggregate(logits, m.hparams.label_encoder.ind2lab).cpu().numpy()
        elapsed = (time.perf_counter()-start)*1000/len(batch)
        for r, prob in zip(batch, probs):
            index = int(prob.argmax()); pred = LABELS[index]
            result.append({'file': r['audio'], 'expected': r['language'], 'predicted': pred,
                'confidence': float(prob[index]), 'rejected': pred == 'unknown' or float(prob[index]) < a.threshold,
                'probs': [float(v) for v in prob], 'batch_amortized_ms': elapsed})
        print(f'{pos+len(batch)}/{len(rows)}', flush=True)
    y = [LABELS.index(r['expected']) for r in result]; pred = [LABELS.index(r['predicted']) for r in result]
    pr, re, f1, count = precision_recall_fscore_support(y, pred, labels=range(4), zero_division=0)
    ece = 0.
    for lo in np.arange(0, 1, .1):
        group = [r for r in result if lo <= r['confidence'] and (r['confidence'] < lo+.1 or lo > .89)]
        if group:
            ece += len(group)/len(result)*abs(np.mean([r['predicted']==r['expected'] for r in group])-np.mean([r['confidence'] for r in group]))
    known = [r for r in result if r['expected'] != 'unknown']; unknown = [r for r in result if r['expected'] == 'unknown']
    summary = {'n': len(rows), 'labels': LABELS, 'seconds': a.seconds, 'accuracy': float(np.mean(np.array(y)==pred)),
        'known_accuracy': np.mean([r['expected']==r['predicted'] for r in known]).item() if known else None,
        'macro_f1': float(np.mean(f1)), 'per_class': {c: {'precision': float(pr[i]), 'recall': float(re[i]), 'f1': float(f1[i]), 'n': int(count[i])} for i,c in enumerate(LABELS)},
        'confusion_matrix': confusion_matrix(y,pred,labels=range(4)).tolist(), 'ece_10_bins': float(ece), 'threshold': a.threshold,
        'far': float(np.mean([not r['rejected'] for r in unknown])) if unknown else None,
        'frr': float(np.mean([r['rejected'] for r in known])) if known else None,
        'mean_batch_amortized_ms': float(np.mean([r['batch_amortized_ms'] for r in result])),
        'load_s': load, 'rss_mb': psutil.Process().memory_info().rss/1048576, 'device': a.device}
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    (a.output/'predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result),encoding='utf8')
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == '__main__':
    main()
