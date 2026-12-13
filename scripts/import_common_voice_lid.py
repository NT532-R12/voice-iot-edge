"""Import locally obtained Common Voice official splits into WAV+JSONL manifests.

Example: --locale en=path/to/en --locale vi=path/to/vi --locale ja=path/to/ja
Other locale keys become unknown. Each directory must contain clips/ and
train.tsv, dev.tsv, test.tsv. No downloads or credentials are handled here.
"""
import argparse
import csv
import hashlib
import json
import math
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--locale',action='append',required=True,help='locale=extracted/CommonVoice/path')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--version',required=True,help='source release identifier, e.g. cv-17')
    a=p.parse_args()
    if a.output.exists():raise SystemExit('Output exists; choose a fresh path')
    dirs={}
    for spec in a.locale:
        code,folder=spec.split('=',1);dirs[code]=Path(folder).resolve()
    for folder in dirs.values():
        if not folder.is_dir():raise FileNotFoundError(folder)
    a.output.mkdir(parents=True);ownership={'speaker':{},'sentence':{},'audio':{}};manifests={}
    for split,remote in [('train','train'),('val','dev'),('test','test')]:
        records=[]; audio_hashes=set()
        for locale,folder in dirs.items():
            meta=folder/(remote+'.tsv');clips=(folder/'clips').resolve()
            with meta.open(encoding='utf8',newline='') as f:
                for row in csv.DictReader(f,delimiter='\t'):
                    speaker=(row.get('client_id') or '').strip();sentence=(row.get('sentence') or '').strip();name=(row.get('path') or '').strip()
                    if not speaker or not sentence or not name:continue
                    source=(clips/name).resolve()
                    if not source.is_relative_to(clips) or not source.is_file():raise ValueError(f'invalid audio path {name}')
                    data,sr=sf.read(source,dtype='float32',always_2d=True);data=data.mean(axis=1)
                    if sr!=16000:
                        gcd=math.gcd(sr,16000);data=resample_poly(data,16000//gcd,sr//gcd).astype(np.float32)
                    if not len(data):continue
                    pcm=np.clip(data*32768,-32768,32767).astype('<i2')
                    digest=hashlib.sha256(pcm.tobytes()).hexdigest()
                    sentence_key=' '.join(unicodedata.normalize('NFKC',sentence).casefold().split())
                    for kind,key in [('speaker',speaker),('sentence',sentence_key),('audio',digest)]:
                        previous=ownership[kind].setdefault(key,split)
                        if previous!=split:raise ValueError(f'{kind} overlaps {previous} and {split}: {name}')
                    if digest in audio_hashes:continue
                    audio_hashes.add(digest)
                    target=a.output/'audio'/split/locale/(digest+'.wav');target.parent.mkdir(parents=True,exist_ok=True)
                    if target.exists():continue
                    sf.write(target,pcm,16000,subtype='PCM_16')
                    label=locale if locale in {'en','vi','ja'} else 'unknown'
                    records.append({'audio':str(target.resolve()),'language':label,'source':'commonvoice:'+a.version,
                        'source_locale':locale,'official_split':remote,'original_file':name,
                        'speaker_id':speaker,'sentence_id':hashlib.sha256(sentence_key.encode('utf8')).hexdigest(),
                        'text':sentence})
        manifests[split]=records
        print(split,'total',len(records),'classes',dict(Counter(r['language'] for r in records)),flush=True)
    folder=a.output/'manifests';folder.mkdir()
    for split,rows in manifests.items():
        (folder/f'{split}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf8')

if __name__=='__main__':main()
