"""Build bounded FLEURS splits without resplitting speakers or duplicating clips.

Uses existing EN/VI official-split WAVs, streams JA/FR/DE/ES from pinned FLEURS.
Official split speaker independence is a source assertion, not ID-level proof.
Prior pilot validation/test files are excluded from the new validation/test.
"""
import argparse
import csv
import io
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path

import httpx

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_datasets import _ChunkedReader, _bytes_to_16k_mono_pcm16, _pcm_wav_bytes
REV='70bb2e84b976b7e960aa89f1c648e09c59f894dd'
BASE=f'https://huggingface.co/datasets/google/fleurs/resolve/{REV}/data'
SPLITS={'train':'train','val':'dev','test':'test'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'data/lid-fleurs-large')
    p.add_argument('--existing',type=Path,default=ROOT/'data/stt-fleurs-run2/manifests')
    p.add_argument('--pilot',type=Path,default=ROOT/'data/lid-fleurs-pilot/manifests')
    p.add_argument('--train-per-class',type=int,default=1500)
    p.add_argument('--eval-per-class',type=int,default=70)
    a=p.parse_args(); out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if any((out/'manifests'/f'{s}.jsonl').exists() for s in SPLITS):
        raise SystemExit('Output manifests already exist; choose a new output directory')
    prior={}
    for s in SPLITS:
        path=a.pilot/f'{s}.jsonl'
        prior[s]={(r['source_locale'],r['original_file']) for r in (json.loads(x) for x in path.read_text(encoding='utf8').splitlines() if x)} if path.exists() else set()
    with httpx.Client(follow_redirects=True,timeout=120) as client:
        for split,remote in SPLITS.items():
            target=a.train_per_class if split=='train' else a.eval_per_class
            excluded=prior[split] if split!='train' else set()
            data=[json.loads(x) for x in (a.existing/f'{split}.jsonl').read_text(encoding='utf8').splitlines() if x]
            rows=[]
            for label,locale in [('en','en_us'),('vi','vi_vn')]:
                # Recover source sentence IDs and verify original file belongs to that official split.
                response=client.get(f'{BASE}/{locale}/{remote}.tsv');response.raise_for_status()
                meta={Path(x[1]).name:x for x in csv.reader(io.StringIO(response.text),delimiter='\t',quoting=csv.QUOTE_NONE) if len(x)>=4}
                for item in data:
                    name=item.get('original_file','')
                    if item.get('language')!=label or item.get('official_split')!=remote or name not in meta or (locale,name) in excluded: continue
                    path=Path(item['audio'])
                    if not path.is_file(): continue
                    rows.append({'audio':str(path.resolve()),'language':label,'source':'google/fleurs','source_locale':locale,
                        'official_split':remote,'original_file':name,'speaker_id':None,'sentence_id':meta[name][0], 'text':meta[name][3]})
                    if sum(x['language']==label for x in rows)>=target:break
                print(split,label,'found',sum(x['language']==label for x in rows),'requested',target,flush=True)
            for label,locale,quota in [('ja','ja_jp',target),('unknown','fr_fr',(target+2)//3),('unknown','de_de',(target+1)//3),('unknown','es_419',target//3)]:
                print(split,label,locale,'request',quota,flush=True)
                response=client.get(f'{BASE}/{locale}/{remote}.tsv');response.raise_for_status()
                meta={Path(x[1]).name:x for x in csv.reader(io.StringIO(response.text),delimiter='\t',quoting=csv.QUOTE_NONE) if len(x)>=4}
                count=0
                with client.stream('GET',f'{BASE}/{locale}/audio/{remote}.tar.gz') as response:
                    response.raise_for_status()
                    stream=io.BufferedReader(_ChunkedReader(response.iter_bytes(chunk_size=65536)),buffer_size=65536)
                    with tarfile.open(fileobj=stream,mode='r|gz') as archive:
                        for member in archive:
                            name=Path(member.name).name
                            if not member.isfile() or name not in meta or (locale,name) in excluded:continue
                            f=archive.extractfile(member)
                            pcm=_bytes_to_16k_mono_pcm16(f.read(),None,trim_silence=False) if f else None
                            if pcm is None or len(pcm)<16000:continue
                            path=out/'audio'/split/locale/name;path.parent.mkdir(parents=True,exist_ok=True)
                            if not path.exists():path.write_bytes(_pcm_wav_bytes(pcm))
                            info=meta[name]
                            rows.append({'audio':str(path),'language':label,'source':'google/fleurs','source_locale':locale,
                                'official_split':remote,'original_file':name,'speaker_id':None,'sentence_id':info[0],'text':info[3]})
                            count+=1
                            if count>=quota:break
                print(split,locale,'got',count,flush=True)
            target_path=out/'manifests'/f'{split}.jsonl';target_path.parent.mkdir(parents=True,exist_ok=True)
            target_path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8')
            print('wrote',target_path,'counts',dict(Counter(x['language'] for x in rows)),flush=True)

if __name__=='__main__':main()
