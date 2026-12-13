"""Read-only numerical checks for existing CNN training and runtime parity."""
import json
import sys
from collections import Counter
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from edge.ai.language_id import EdgeLanguageIdentifier
from scripts.train_lid_fleurs_pilot import AudioSet, LABELS, forward

def main():
    paths={s:ROOT/'data/lid-fleurs-pilot/manifests'/f'{s}.jsonl' for s in ('train','val','test')}
    rows={k:[json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s] for k,p in paths.items()}
    dataset=AudioSet(rows['train'][:1],False)
    x,label=dataset[0]
    runtime=EdgeLanguageIdentifier(str(ROOT/'models/language_cnn_model.pt'))
    captured=[]
    hook=runtime._model.register_forward_pre_hook(lambda model,inputs:captured.append(inputs[0].detach().clone()))
    runtime.predict(Path(rows['train'][0]['audio']));hook.remove()
    runtime._model.eval()
    with torch.no_grad():
        a=runtime._model(x[None]);b=forward(runtime._model,x[None],False)
    ckpt=torch.load(ROOT/'artifacts/lid-fleurs-pilot/language_cnn_pilot.pt',map_location='cpu',weights_only=False)
    bn={k:{'mean_abs':float(v.abs().mean()),'min':float(v.min()),'max':float(v.max())}
        for k,v in ckpt['state_dict'].items() if k.endswith(('running_mean','running_var'))}
    result={'training_labels':LABELS,'runtime_labels':runtime.labels,'first_target':label,
        'split_counts':{k:dict(Counter(x['language'] for x in v)) for k,v in rows.items()},
        'waveform_max_abs_difference':float((captured[0]-x[None]).abs().max()),
        'forward_logits_max_abs_difference':float((a-b).abs().max()),
        'batchnorm_stats':bn,
        'notes':'one unaugmented example, not proof of all datasets or other frontends'}
    out=ROOT/'reports/lid-large-1';out.mkdir(parents=True,exist_ok=True)
    (out/'pipeline-check.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
