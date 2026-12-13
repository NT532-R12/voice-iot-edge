"""Create separate synthetic silence/noise/mixed-language challenges per official split.

Mixed examples concatenate two different-language source clips within the same
split. They are synthetic sequences, not real natural code-switch recordings.
"""
import argparse
import json
import wave
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def read(path):
    with wave.open(path,'rb') as f:
        if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(16000,1,2):raise ValueError('bad WAV')
        return np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').copy()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'data/lid-fleurs-large/manifests')
    p.add_argument('--output',type=Path,default=ROOT/'data/lid-fleurs-large/unknown-challenges')
    a=p.parse_args()
    if a.output.exists():raise SystemExit('Output exists; choose new path')
    a.output.mkdir(parents=True)
    for split,seed,count in [('train',42,30),('val',123,10),('test',456,10)]:
        rows=[json.loads(x) for x in (a.input/(split+'.jsonl')).read_text(encoding='utf8').splitlines() if x]
        en=[r for r in rows if r['language']=='en'];vi=[r for r in rows if r['language']=='vi']
        if min(len(en),len(vi))<count:raise ValueError('insufficient split-safe source clips')
        rng=np.random.default_rng(seed);results=[]
        for kind in ('silence','white_noise','synthetic_mixed_en_vi'):
            # All-zero signals become identical after padding; keep a single
            # held-out silence example instead of inflating train/eval counts.
            samples = (1 if split == 'test' else 0) if kind == 'silence' else count
            for i in range(samples):
                if kind=='silence':audio=np.zeros(32000+(i*29),dtype='<i2')
                elif kind=='white_noise':audio=np.clip(rng.normal(0,1000,32000+i*29),-32768,32767).astype('<i2')
                else:audio=np.concatenate([read(en[i]['audio'])[:24000],read(vi[i]['audio'])[:24000]])
                dst=a.output/f'{split}-{kind}-{i:03d}.wav'
                with wave.open(str(dst),'wb') as f:
                    f.setparams((1,2,16000,0,'NONE','not compressed'));f.writeframes(audio.tobytes())
                results.append({'audio':str(dst.resolve()),'language':'unknown','condition':kind,
                                'source':'synthetic_challenge','split':split,
                                'parents':[en[i]['audio'],vi[i]['audio']] if kind.startswith('synthetic_mixed') else []})
        (a.output/f'{split}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results),encoding='utf8')
        print(split,len(results),flush=True)

if __name__=='__main__':main()
