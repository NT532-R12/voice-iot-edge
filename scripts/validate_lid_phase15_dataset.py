"""Validate new independently collected speaker-labelled LID manifests before locking."""
import argparse,hashlib,json,re,unicodedata,wave
from pathlib import Path

def norm(text):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',text).casefold()).strip()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--existing',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise SystemExit('output exists: use fresh report path')
    old_hash=set();old_text=set()
    for path in a.existing.glob('*.jsonl'):
        for line in path.read_text(encoding='utf8').splitlines():
            if not line.strip():continue
            r=json.loads(line);audio=Path(r['audio'])
            if not audio.is_file():raise ValueError(f'missing existing audio: {audio}')
            old_hash.add(hashlib.sha256(audio.read_bytes()).hexdigest())
            if r.get('text'):old_text.add(norm(r['text']))
    seen_audio={};seen_speaker={};seen_text={};counts={};errors=[]
    for split in ('train','val','test'):
        path=a.data/(split+'.jsonl')
        if not path.is_file():raise ValueError(f'missing {path}')
        for line in path.read_text(encoding='utf8').splitlines():
            if not line.strip():continue
            r=json.loads(line);lang=r.get('language');speaker=r.get('speaker_id');source=r.get('source');text=r.get('text');audio=Path(r['audio'])
            if lang not in ('en','ja','vi','unknown') or not speaker or not source or not text:raise ValueError('language, speaker_id, source, text and audio required')
            if not audio.is_file():raise ValueError(f'missing {audio}')
            with wave.open(str(audio),'rb') as f:
                if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(16000,1,2):raise ValueError(f'not 16k PCM16 mono: {audio}')
                duration=f.getnframes()/16000
            if not 1<=duration<=4:errors.append(f'duration out of 1-4s: {audio}')
            digest=hashlib.sha256(audio.read_bytes()).hexdigest();sentence=norm(text);sp=(source,speaker)
            if digest in old_hash or sentence in old_text:errors.append(f'overlap with historical dataset: {audio}')
            for store,key,kind in ((seen_audio,digest,'audio'),(seen_speaker,sp,'speaker'),(seen_text,sentence,'sentence')):
                if key in store and store[key]!=split:errors.append(f'{kind} crosses split: {audio}')
                store.setdefault(key,split)
            counts.setdefault(split,{});counts[split][lang]=counts[split].get(lang,0)+1
    if not all(counts.get(s) for s in ('train','val','test')):errors.append('empty split')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'counts':counts,'errors':errors,'pass':not errors,'note':'metadata and exact-hash checks do not prove speaker identity or acoustic independence'},ensure_ascii=False,indent=2),encoding='utf8')
    if errors:raise SystemExit(f'validation failed: {len(errors)} errors; see {a.output}')
    print('validated; manually verify provenance and freeze test before model selection')
if __name__=='__main__':main()
